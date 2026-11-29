"""Chat template used to render the final prompt, and its token overhead.

The prompt always has the same skeleton: one ``system`` message and one ``user`` message,
followed by the generation prefix. History, memory, documents and tool outputs become
sections inside those messages. So the template overhead is a constant per request that we
can *measure* by rendering the empty skeleton with the real tokenizer. It does not have to be
guessed.

The markers are counted as ordinary text. Real providers encode ``<|im_start|>`` and similar
markers as single special tokens, so this over-counts by a few tokens per message. That is
intentional: it errs on the safe side.

Boundary slack: BPE counts are not additive. ``count(prefix + content + suffix)`` can exceed
``count(prefix) + count(content) + count(suffix)``, because characters on either side of a
boundary can merge into a different pre-token. Over 20k random strings the worst case was
+1 token per message for this template. We reserve one token per content boundary (two per
message). The assembler still recounts the fully rendered prompt as its final guarantee.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from assembler.schema import ContextItem, Source
from assembler.tokenizer import Tokenizer

Role = Literal["system", "user", "assistant", "tool"]

SKELETON_ROLES: tuple[Role, ...] = ("system", "user")


@dataclass(frozen=True)
class ChatTemplate:
    name: str = "chatml"
    message_format: str = "<|im_start|>{role}\n{content}<|im_end|>\n"
    generation_prefix: str = "<|im_start|>assistant\n"
    boundary_slack_per_message: int = 2  # one token per content boundary (start and end)

    def render_message(self, role: Role, content: str) -> str:
        return self.message_format.format(role=role, content=content)

    def render(self, messages: Sequence[tuple[Role, str]]) -> str:
        return "".join(self.render_message(r, c) for r, c in messages) + self.generation_prefix

    def overhead(self, tokenizer: Tokenizer, roles: Sequence[Role] = SKELETON_ROLES) -> int:
        """Tokens the template adds on top of the message contents. This is measured by
        rendering an empty chat, plus the boundary slack."""
        empty = tokenizer.count(self.render([(r, "") for r in roles]))
        return empty + self.boundary_slack_per_message * len(roles)


DEFAULT_TEMPLATE = ChatTemplate()


# Per-item rendering.
#
# Every scored item is rendered with its own short label ("[hist-007] user: ...") and a blank
# line after it. Because each item carries its own label, there are no per-source section
# headers, and the ordering stage is free to interleave sources (for example to put the best
# evidence at the edges of the prompt). It also means the whole per-item overhead lives in the
# item's packing weight; nothing is hidden in a section header.

ITEM_SEPARATOR = "\n\n"
ITEM_BOUNDARY_SLACK = 1  # BPE merges across an item boundary cost at most +1 (see module doc)


def item_label(item: ContextItem) -> str:
    """The label that precedes an item's content inside the prompt."""
    src = item.source
    if src is Source.history:
        return f"[{item.id}] {item.metadata.get('role', 'user')}: "
    if src is Source.memory:
        return f"[{item.id}] memory: "
    if src is Source.retrieval:
        return f"[{item.id}] document:\n"
    if src is Source.tool:
        name = item.metadata.get("tool_name")
        return f"[{item.id}] tool output ({name}):\n" if name else f"[{item.id}] tool output:\n"
    return ""  # system items and the user turn are rendered verbatim


def render_item(item: ContextItem, content: str | None = None) -> str:
    """Render ``item`` (optionally with replacement ``content``, e.g. after compression)."""
    body = item.content if content is None else content
    return item_label(item) + body + ITEM_SEPARATOR


def item_weight(tokenizer: Tokenizer, item: ContextItem, content: str | None = None) -> int:
    """Tokens an item costs inside the prompt: its rendered form counted with the real
    tokenizer, plus one token of boundary slack."""
    return tokenizer.count(render_item(item, content)) + ITEM_BOUNDARY_SLACK
