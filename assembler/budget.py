"""Budget policies that split the available tokens across context sources.

Pipeline stage: Request, then classify need, then **allocate per source**, then rank, compress,
pack.

1. :func:`compute_available` is the core arithmetic. It decides how many tokens the scored
   (non-pinned) items may use in total, and raises :class:`BudgetError` instead of ever
   dropping pinned items.
2. :class:`OutputReservePolicy` decides how many tokens to keep free for the answer.
3. A :class:`BudgetPolicy` splits ``available`` into per-source quotas:
   * ``static``: fixed shares.
   * ``adaptive``: shares shifted by the query's need, then demand-capped water-filling.
   * ``global``: no quotas, so the knapsack decides (an ablation).
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, ClassVar, Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator

from assembler.schema import AssemblyRequest, Priority, ScoredItem, Source
from assembler.scoring import ScoringParams
from assembler.template import DEFAULT_TEMPLATE, SKELETON_ROLES, ChatTemplate, item_weight
from assembler.tokenizer import Tokenizer


class BudgetError(ValueError):
    """The pinned items (plus template margin) do not fit the prompt budget, or pinned items
    plus the output reserve do not fit the window. This is never resolved by silently dropping
    pinned content."""


# 1. core arithmetic


def compute_available(
    *,
    budget: int,
    model_window: int,
    output_reserve: int,
    pinned_tokens: int,
    safety_margin: int,
) -> int:
    """Tokens left for scored items. ``budget`` caps the *prompt* only (as in the brief's
    example manifest: 3712 used + 512 reserved against a 4000 budget); the output reserve is
    taken out of the model window:

        available = min(budget, model_window - output_reserve) - pinned_tokens - safety_margin

    So any prompt that fits ``available`` satisfies both invariants:
    ``used <= budget`` and ``used + reserve <= model_window``.

    ``safety_margin`` is the chat-template overhead, measured with the tokenizer (see
    :func:`safety_margin`). Raises :class:`BudgetError` when ``pinned + margin > budget`` or
    ``pinned + reserve + margin > model_window``.
    """
    for name, v in {
        "output_reserve": output_reserve,
        "pinned_tokens": pinned_tokens,
        "safety_margin": safety_margin,
    }.items():
        if v < 0:
            raise ValueError(f"{name} must be non-negative, got {v}")
    if budget <= 0 or model_window <= 0:
        raise ValueError("budget and model_window must be positive")
    fixed = pinned_tokens + safety_margin
    if fixed > budget:
        raise BudgetError(
            f"pinned items exceed budget: pinned {pinned_tokens} + template {safety_margin} "
            f"> budget {budget}"
        )
    if fixed + output_reserve > model_window:
        raise BudgetError(
            f"pinned items + reserve exceed window: pinned {pinned_tokens} + reserve "
            f"{output_reserve} + template {safety_margin} > window {model_window}"
        )
    return min(budget, model_window - output_reserve) - fixed


def safety_margin(
    tokenizer: Tokenizer,
    template: ChatTemplate = DEFAULT_TEMPLATE,
    roles: Sequence[Any] = SKELETON_ROLES,
) -> int:
    """Template and role overhead. It is computed by rendering an empty chat with the
    tokenizer, not guessed."""
    return template.overhead(tokenizer, roles)


# 2. output reserve


class AnswerType(StrEnum):
    factoid = "factoid"
    explanation = "explanation"
    default = "default"


_EXPLANATION_RE = re.compile(
    r"\b(why|explain|describe|how (do|does|did|can|could|should|would|to)|walk me through|"
    r"what are the (steps|differences|reasons)|compare|pros and cons|in detail)\b",
    re.IGNORECASE,
)
_FACTOID_RE = re.compile(
    r"^\s*(who|whom|whose|what|when|where|which|how (many|much|old|long|far|tall|big)|"
    r"in (what|which)|is|are|was|were|did|does|do|has|have|had|can|could|name)\b",
    re.IGNORECASE,
)


_WH_ANYWHERE_RE = re.compile(
    r"\b(who|whom|whose|what|when|where|which|how (many|much|old|long|far|tall|big))\b",
    re.IGNORECASE,
)
SHORT_QUESTION_WORDS = 40


def classify_answer_type(query: str) -> AnswerType:
    """Cheap and deterministic. Explanation cues win, so "What are the reasons ..." is an
    explanation. Next comes a factoid opener, or a wh-word anywhere in a short question
    (HotpotQA often ends with "... in what city?"). Everything else is default."""
    if _EXPLANATION_RE.search(query):
        return AnswerType.explanation
    if _FACTOID_RE.search(query):
        return AnswerType.factoid
    is_short_question = query.rstrip().endswith("?") and len(query.split()) <= SHORT_QUESTION_WORDS
    if is_short_question and _WH_ANYWHERE_RE.search(query):
        return AnswerType.factoid
    return AnswerType.default


class ReserveDecision(BaseModel):
    """The output reserve that was chosen, recorded in the trace."""

    model_config = ConfigDict(frozen=True)

    tokens: int = Field(ge=0)
    mode: Literal["fixed", "by_answer_type", "explicit"]
    answer_type: AnswerType | None = None
    requested: int = Field(ge=0)  # value before the window-fraction cap
    capped: bool = False


class OutputReservePolicy(BaseModel):
    """How many tokens to keep free for the model's answer.

    * ``fixed``: always ``fixed_tokens``.
    * ``by_answer_type``: short factoid gives 64, explanation gives 256, otherwise 512.

    The value is always capped at ``max_window_fraction`` of the window, so a huge reserve
    cannot starve the prompt. An explicit ``request.output_reserve`` overrides the policy
    (the cap still applies).
    """

    model_config = ConfigDict(frozen=True)

    mode: Literal["fixed", "by_answer_type"] = "by_answer_type"
    fixed_tokens: int = Field(default=512, ge=0)
    factoid_tokens: int = Field(default=64, ge=0)
    explanation_tokens: int = Field(default=256, ge=0)
    default_tokens: int = Field(default=512, ge=0)
    max_window_fraction: float = Field(default=0.25, gt=0, le=1)

    def decide(self, request: AssemblyRequest) -> ReserveDecision:
        answer_type: AnswerType | None = None
        mode: Literal["fixed", "by_answer_type", "explicit"]
        if request.output_reserve is not None:
            mode, requested = "explicit", request.output_reserve
        elif self.mode == "fixed":
            mode, requested = "fixed", self.fixed_tokens
        else:
            mode = "by_answer_type"
            answer_type = classify_answer_type(request.query)
            requested = {
                AnswerType.factoid: self.factoid_tokens,
                AnswerType.explanation: self.explanation_tokens,
                AnswerType.default: self.default_tokens,
            }[answer_type]
        cap = math.floor(request.model_window * self.max_window_fraction)
        tokens = min(requested, cap)
        return ReserveDecision(
            tokens=tokens,
            mode=mode,
            answer_type=answer_type,
            requested=requested,
            capped=tokens < requested,
        )


# need classification


class NeedClass(StrEnum):
    knowledge = "knowledge"
    follow_up = "follow_up"
    mixed = "mixed"


class NeedDecision(BaseModel):
    model_config = ConfigDict(frozen=True)

    need: NeedClass
    knowledge_score: float
    follow_up_score: float
    cues: list[str]


_WH_START = re.compile(
    r"^\s*(who|whom|whose|what|when|where|which|how (many|much|old|long|far|tall|big)|"
    r"in (what|which)|what year|is|are|was|were|did|does|do|has|have|had)\b",
    re.IGNORECASE,
)
_COMPARISON = re.compile(
    r"\b(both|either|neither|same|older|younger|larger|smaller|bigger|longer|shorter|"
    r"higher|lower|more|less|fewer|first|than|compared)\b",
    re.IGNORECASE,
)
_FOLLOW_UP_PHRASES = re.compile(
    r"\b(as i (said|mentioned|asked)|you (said|mentioned|told me)|(did|do) you (say|mean)|"
    r"(said|mentioned|discussed|asked) (earlier|before|above)|from earlier|earlier you|"
    r"go back to|going back to|what about|how about|that one|the one you|"
    r"previous(ly)?|last (answer|message|question|time)|again|tell me more|"
    r"more about (it|that|this))\b",
    re.IGNORECASE,
)
_LEADING_CONNECTIVE = re.compile(r"^\s*(and|so|but|also|then|ok|okay)\b", re.IGNORECASE)
# Personal pronouns only. "that" and "this" are left out because questions use them
# relatively ("a film that ..."), not anaphorically.
_ANAPHORA = re.compile(
    r"\b(it|he|she|they|them|him|her|his|its|their|those|these)\b", re.IGNORECASE
)
# Capitalised sentence openers that are not entities.
_NON_ENTITY_OPENERS = frozenset(
    "A An The This That These Those What Which Who Whom Whose When Where Why How In On At Of "
    "For From By With Is Are Was Were Did Does Do Has Have Had Can Could Would Should Will "
    "As And But So Also Then Ok Okay Tell Please Name Give Show I".split()
)
_CAPITALISED = re.compile(r"\b[A-Z][\w'’&.\-]*")
_NUMBER = re.compile(r"\b\d{2,4}\b")

SimilarityFn = Callable[[str, Sequence[str]], float]


def _named_entities(query: str) -> list[str]:
    """Capitalised words, including the opener unless it is a function word or wh-word.
    A crude, dependency-free NER proxy."""
    out = []
    for m in _CAPITALISED.finditer(query):
        word = m.group(0)
        if word in {"I", "I'm", "I've"}:
            continue
        if m.start() == len(query) - len(query.lstrip()) and word in _NON_ENTITY_OPENERS:
            continue
        out.append(word)
    return out


def classify_need(
    query: str,
    recent_user_turns: Sequence[str] = (),
    similarity_fn: SimilarityFn | None = None,
    similarity_threshold: float = 0.6,
) -> NeedDecision:
    """Deterministic keyword and regex classifier: KNOWLEDGE vs FOLLOW_UP vs MIXED.

    Knowledge cues: a wh- or yes/no opener, named entities (up to 2 points), comparison words,
    numbers or years. Follow-up cues: explicit back-references ("as I said", "what about"),
    a leading connective ("and ..."), and anaphora when no entity is named. If a
    ``similarity_fn`` is given (for example an embedding cosine against recent user turns),
    a high similarity also counts as a follow-up cue.
    """
    k, f, cues = 0.0, 0.0, []
    if _WH_START.search(query):
        k += 1
        cues.append("k:wh_or_yes_no_opener")
    elif query.rstrip().endswith("?") and _WH_ANYWHERE_RE.search(query):
        k += 1
        cues.append("k:embedded_wh")  # "... in what city?"
    ents = _named_entities(query)
    if ents:
        k += min(2, len(ents))
        cues.append(f"k:entities={len(ents)}")
    if _COMPARISON.search(query):
        k += 1
        cues.append("k:comparison")
    if _NUMBER.search(query):
        k += 0.5
        cues.append("k:number")
    phrases = _FOLLOW_UP_PHRASES.findall(query)
    if phrases:
        f += 2 * len(phrases)
        cues.append(f"f:back_reference x{len(phrases)}")
    if _LEADING_CONNECTIVE.search(query):
        f += 1
        cues.append("f:leading_connective")
    if not ents and _ANAPHORA.search(query):
        f += 1
        cues.append("f:anaphora_without_entity")
    if similarity_fn is not None and recent_user_turns:
        sim = similarity_fn(query, recent_user_turns)
        if sim >= similarity_threshold:
            f += 2
            cues.append(f"f:similar_to_recent_turn={sim:.2f}")

    if k == 0 and f == 0:
        need = NeedClass.mixed
    elif f >= 2 and k >= 2:
        need = NeedClass.mixed
    elif f > k:
        need = NeedClass.follow_up
    else:
        need = NeedClass.knowledge
    return NeedDecision(need=need, knowledge_score=k, follow_up_score=f, cues=cues)


# 3. policy protocol and helpers

BUDGETED_SOURCES: tuple[Source, ...] = (
    Source.system,
    Source.history,
    Source.memory,
    Source.retrieval,
    Source.tool,
)

DEFAULT_SHARES: dict[Source, float] = {
    Source.system: 0.10,
    Source.history: 0.30,
    Source.memory: 0.15,
    Source.retrieval: 0.35,
    Source.tool: 0.10,
}
KNOWLEDGE_SHARES: dict[Source, float] = {
    Source.system: 0.10,
    Source.history: 0.15,
    Source.memory: 0.10,
    Source.retrieval: 0.55,
    Source.tool: 0.10,
}
FOLLOW_UP_SHARES: dict[Source, float] = {
    Source.system: 0.10,
    Source.history: 0.45,
    Source.memory: 0.10,
    Source.retrieval: 0.25,
    Source.tool: 0.10,
}


@dataclass(frozen=True)
class Allocation:
    """Per-source token quotas and a human-readable explanation for the trace.

    With ``enforce_quotas=False`` (the ``global`` policy) ``per_source`` is empty, and the
    packer is constrained only by the overall ``available``.
    """

    per_source: dict[Source, int]
    explanation: dict[str, Any] = field(default_factory=dict)
    enforce_quotas: bool = True

    @property
    def total(self) -> int:
        return sum(self.per_source.values())


ScoredBySource = Mapping[Source, Sequence[ScoredItem]]


class BudgetPolicy(Protocol):
    name: str

    def allocate(
        self, request: AssemblyRequest, scored_items_by_source: ScoredBySource, available: int
    ) -> Allocation: ...


def _present(scored: ScoredBySource) -> list[Source]:
    """Budgeted sources that have at least one scored item. Pinned items never appear here.
    For the system source, only non-pinned system items count."""
    return [
        s
        for s in BUDGETED_SOURCES
        if any(si.item.priority is Priority.scored for si in scored.get(s, ()))
    ]


def _largest_remainder(total: int, weights: Mapping[Source, float]) -> dict[Source, int]:
    """Split the integer ``total`` proportionally to ``weights``. The parts sum exactly to
    ``total`` (or are all 0 if every weight is 0). Ties go to the earlier source in
    BUDGETED_SOURCES order, which makes the result deterministic."""
    keys = [s for s in BUDGETED_SOURCES if s in weights]
    wsum = sum(max(0.0, weights[s]) for s in keys)
    if total <= 0 or wsum <= 0:
        return {s: 0 for s in keys}
    exact = {s: total * max(0.0, weights[s]) / wsum for s in keys}
    out = {s: math.floor(exact[s]) for s in keys}
    rest = total - sum(out.values())
    order = sorted(keys, key=lambda s: (-(exact[s] - out[s]), keys.index(s)))
    for s in order[:rest]:
        out[s] += 1
    return out


def _water_fill(
    total: int, weights: Mapping[Source, float], caps: Mapping[Source, int]
) -> dict[Source, int]:
    """Give out up to ``total`` units proportionally to ``weights``, never exceeding ``caps``.
    Whatever a capped source cannot absorb flows to the others. Repeats until all units are
    placed or every source is full."""
    alloc = {s: 0 for s in weights}
    remaining = total
    open_ = {s for s in weights if caps.get(s, 0) > 0 and weights[s] > 0}
    while remaining > 0 and open_:
        part = _largest_remainder(remaining, {s: weights[s] for s in open_})
        progressed = 0
        for s, give in part.items():
            give = min(give, caps[s] - alloc[s])
            alloc[s] += give
            progressed += give
            if alloc[s] >= caps[s]:
                open_.discard(s)
        remaining -= progressed
        if progressed == 0:  # rounding gave everything to full sources; fall back to one unit each
            for s in sorted(open_, key=BUDGETED_SOURCES.index):
                if remaining == 0:
                    break
                alloc[s] += 1
                remaining -= 1
                if alloc[s] >= caps[s]:
                    open_.discard(s)
    return alloc


def _validate_shares(v: dict[Source, float]) -> dict[Source, float]:
    if any(x < 0 for x in v.values()):
        raise ValueError("shares must be non-negative")
    if sum(v.values()) <= 0:
        raise ValueError("shares must not all be zero")
    return v


def _relevance_of(si: ScoredItem) -> float:
    """Per-request normalised relevance (z-score) when the scorer provided it, otherwise the
    utility score (hand-built items in tests and direct API callers)."""
    return si.relevance if si.relevance is not None else si.score


# 4. static policy


class StaticPolicy(BaseModel):
    """Fixed shares, renormalised over the sources that actually have scored items.

    The system share only covers *non-pinned* system items. Pinned ones were already
    subtracted in :func:`compute_available`.
    """

    model_config = ConfigDict(frozen=True)
    name: ClassVar[str] = "static"

    shares: dict[Source, float] = Field(default_factory=lambda: dict(DEFAULT_SHARES))
    scoring: ScoringParams = Field(default_factory=ScoringParams)  # how items are scored

    @field_validator("shares")
    @classmethod
    def _check_shares(cls, v: dict[Source, float]) -> dict[Source, float]:
        return _validate_shares(v)

    def allocate(
        self, request: AssemblyRequest, scored_items_by_source: ScoredBySource, available: int
    ) -> Allocation:
        present = _present(scored_items_by_source)
        weights = {s: self.shares.get(s, 0.0) for s in present}
        per_source = _largest_remainder(available, weights)
        assert sum(per_source.values()) <= available
        return Allocation(
            per_source=per_source,
            explanation={
                "policy": self.name,
                "available": available,
                "present_sources": [s.value for s in present],
                "shares": {s.value: round(w, 4) for s, w in weights.items()},
            },
        )


# 5. dynamic ("adaptive") policy


class DynamicPolicy(BaseModel):
    """Shifts shares by the query's need, then applies demand-capped water-filling.

    a) :func:`classify_need` picks a share vector (knowledge leans on retrieval, follow-up
       leans on history, mixed uses the defaults).
    b) Each source gets ``min(share, demand)``, where demand is the token weight of its
       items whose normalised relevance is ``>= floor``. The leftover goes to sources with
       unmet demand, proportionally to that unmet demand. A source gets more than its
       demand only once every demand is met. The surplus then flows by share to sources
       that still have below-floor items, so the packer can still use it.
    """

    model_config = ConfigDict(frozen=True)
    name: ClassVar[str] = "adaptive"

    shares_by_need: dict[NeedClass, dict[Source, float]] = Field(
        default_factory=lambda: {
            NeedClass.knowledge: dict(KNOWLEDGE_SHARES),
            NeedClass.follow_up: dict(FOLLOW_UP_SHARES),
            NeedClass.mixed: dict(DEFAULT_SHARES),
        }
    )
    # None: use the scorer's calibrated floor (scoring.relevance_floor); a number overrides it
    relevance_floor: float | None = None
    recent_turns: int = Field(default=3, ge=0)
    similarity_threshold: float = 0.6
    scoring: ScoringParams = Field(default_factory=ScoringParams)  # how items are scored

    _similarity_fn: SimilarityFn | None = PrivateAttr(default=None)

    @field_validator("shares_by_need")
    @classmethod
    def _check_need_shares(
        cls, v: dict[NeedClass, dict[Source, float]]
    ) -> dict[NeedClass, dict[Source, float]]:
        missing = set(NeedClass) - set(v)
        if missing:
            raise ValueError(f"shares_by_need is missing {sorted(missing)}")
        for shares in v.values():
            _validate_shares(shares)
        return v

    @property
    def floor(self) -> float:
        """The relevance floor in use: the explicit override, else the scorer's floor."""
        if self.relevance_floor is not None:
            return self.relevance_floor
        return self.scoring.relevance_floor

    def with_similarity(self, fn: SimilarityFn | None) -> DynamicPolicy:
        """Return a copy that uses an injected similarity function (for example embeddings).
        The core stays free of network and model dependencies."""
        clone = self.model_copy()
        clone._similarity_fn = fn
        return clone

    def _recent_user_turns(self, request: AssemblyRequest) -> list[str]:
        if self.recent_turns == 0:
            return []
        turns = [
            it
            for it in request.items
            if it.source is Source.history and it.metadata.get("role") == "user"
        ]
        turns.sort(key=lambda it: (str(type(it.created_at)), it.created_at))
        return [it.content for it in turns[-self.recent_turns :]]

    def allocate(
        self, request: AssemblyRequest, scored_items_by_source: ScoredBySource, available: int
    ) -> Allocation:
        need = classify_need(
            request.query,
            self._recent_user_turns(request),
            self._similarity_fn,
            self.similarity_threshold,
        )
        shares = self.shares_by_need[need.need]
        present = _present(scored_items_by_source)
        weights = {s: shares.get(s, 0.0) for s in present}

        def weight_of(s: Source, above_floor: bool) -> int:
            return sum(
                si.weight
                for si in scored_items_by_source.get(s, ())
                if si.item.priority is Priority.scored
                and ((_relevance_of(si) >= self.floor) == above_floor)
            )

        demand = {s: weight_of(s, True) for s in present}
        below = {s: weight_of(s, False) for s in present}

        # step 1: share-based targets, capped by demand
        target = _largest_remainder(available, weights)
        alloc = {s: min(target[s], demand[s]) for s in present}
        leftover = available - sum(alloc.values())

        # step 2: redistribute the leftover by unmet demand (one pass suffices: if
        # leftover < total unmet, each part is <= its unmet; otherwise all demand is met)
        unmet = {s: demand[s] - alloc[s] for s in present}
        redistributed = {s: 0 for s in present}
        if leftover > 0 and sum(unmet.values()) > 0:
            give = _water_fill(
                min(leftover, sum(unmet.values())), {s: float(unmet[s]) for s in present}, unmet
            )
            for s in present:
                alloc[s] += give[s]
                redistributed[s] = give[s]
            leftover = available - sum(alloc.values())

        # step 3: all demand met, so the surplus flows by share to below-floor items
        surplus = {s: 0 for s in present}
        if leftover > 0 and all(alloc[s] >= demand[s] for s in present):
            surplus = _water_fill(leftover, weights, below)
            for s in present:
                alloc[s] += surplus[s]

        assert all(isinstance(v, int) and v >= 0 for v in alloc.values())
        assert sum(alloc.values()) <= available, (alloc, available)
        return Allocation(
            per_source=alloc,
            explanation={
                "policy": self.name,
                "available": available,
                "need": need.model_dump(mode="json"),
                "shares": {s.value: round(w, 4) for s, w in weights.items()},
                "relevance_floor": self.floor,
                "scorer": self.scoring.scorer_key,
                "demand": {s.value: v for s, v in demand.items()},
                "share_targets": {s.value: v for s, v in target.items()},
                "redistributed": {s.value: v for s, v in redistributed.items()},
                "surplus_to_below_floor": {s.value: v for s, v in surplus.items()},
                "unused": available - sum(alloc.values()),
            },
        )


# 6. global policy (ablation)


class GlobalPolicy(BaseModel):
    """No per-source quotas. The packer fills ``available`` purely by utility. This is the
    ablation that shows what the quotas themselves contribute."""

    model_config = ConfigDict(frozen=True)
    name: ClassVar[str] = "global"

    scoring: ScoringParams = Field(default_factory=ScoringParams)  # how items are scored

    def allocate(
        self, request: AssemblyRequest, scored_items_by_source: ScoredBySource, available: int
    ) -> Allocation:
        return Allocation(
            per_source={},
            explanation={"policy": self.name, "available": available, "quotas": "none"},
            enforce_quotas=False,
        )


# 7. registry


@dataclass(frozen=True)
class PolicySpec:
    cls: type[BaseModel]
    default_params: dict[str, Any]
    description: str


def _defaults(cls: type[BaseModel]) -> dict[str, Any]:
    return cls().model_dump(mode="json")


POLICIES: dict[str, PolicySpec] = {
    "static": PolicySpec(
        StaticPolicy,
        _defaults(StaticPolicy),
        "Fixed shares (system 10 / history 30 / memory 15 / retrieval 35 / tools 10), "
        "renormalised over the sources present.",
    ),
    "adaptive": PolicySpec(
        DynamicPolicy,
        _defaults(DynamicPolicy),
        "Classifies the query as knowledge, follow-up or mixed and shifts shares, then caps "
        "each source at its relevant demand and water-fills the leftover.",
    ),
    "global": PolicySpec(
        GlobalPolicy,
        _defaults(GlobalPolicy),
        "No per-source quotas: one global pool and the knapsack decides (ablation).",
    ),
}


def get_policy(name: str, **params: Any) -> BudgetPolicy:
    try:
        spec = POLICIES[name]
    except KeyError as exc:
        raise ValueError(f"unknown policy {name!r}; available: {sorted(POLICIES)}") from exc
    policy: BudgetPolicy = spec.cls(**params)  # type: ignore[assignment]
    return policy


# budget plan: the whole allocation stage for one request


class BudgetPlan(BaseModel):
    model_config = ConfigDict(frozen=True, arbitrary_types_allowed=True)

    reserve: ReserveDecision
    pinned_tokens: int
    safety_margin: int
    available: int
    allocation: Allocation

    def trace(self) -> dict[str, Any]:
        return {
            "reserve": self.reserve.model_dump(mode="json"),
            "pinned_tokens": self.pinned_tokens,
            "safety_margin": self.safety_margin,
            "available": self.available,
            "per_source": {s.value: v for s, v in self.allocation.per_source.items()},
            "enforce_quotas": self.allocation.enforce_quotas,
            "explanation": self.allocation.explanation,
        }


def plan_budget(
    request: AssemblyRequest,
    tokenizer: Tokenizer,
    scored_items_by_source: ScoredBySource,
    policy: BudgetPolicy,
    reserve_policy: OutputReservePolicy | None = None,
    template: ChatTemplate = DEFAULT_TEMPLATE,
) -> BudgetPlan:
    """Reserve the output, subtract the pinned items and template overhead, then allocate."""
    reserve = (reserve_policy or OutputReservePolicy()).decide(request)
    # pinned items are rendered like every other item (separator + boundary slack), so they
    # are charged their rendered weight, not just their content tokens
    pinned = sum(
        item_weight(tokenizer, it) for it in request.items if it.priority is Priority.pinned
    )
    margin = safety_margin(tokenizer, template)
    available = compute_available(
        budget=request.budget,
        model_window=request.model_window,
        output_reserve=reserve.tokens,
        pinned_tokens=pinned,
        safety_margin=margin,
    )
    allocation = policy.allocate(request, scored_items_by_source, available)
    return BudgetPlan(
        reserve=reserve,
        pinned_tokens=pinned,
        safety_margin=margin,
        available=available,
        allocation=allocation,
    )
