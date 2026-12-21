"""Streamlit app for the Context Assembler.

    make ui            # streamlit run ui/app.py

Two tabs:
- **Ask your documents** (first; the Playground): upload PDF/Markdown/text files, ask a
  question, assemble the prompt through the same path as ``POST /assemble`` and optionally
  send the exact prompt to ``ollama:qwen2.5:3b-instruct``.
- **Research inspector**: pick a HotpotQA session (sidebar), change the budget and policy, and
  see what was included, what was dropped and why.

Environment: ``ASSEMBLER_SCORER=bm25`` uses the offline BM25 scorer (no model download);
the default is the shipped hybrid BM25 + MiniLM scorer, the one the evaluation used.
The inspector never calls an LLM; the documents tab calls a local Ollama model only when
you press "Ask". Gold labels are eval-only ground truth, shown so you can see whether the
evidence survived; the assembler never reads them.
"""

from __future__ import annotations

import html
import importlib.util
import os
import sys
import urllib.request
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # `streamlit run ui/app.py` puts ui/ on the path, not the root
    sys.path.insert(0, str(ROOT))

from assembler.budget import POLICIES  # noqa: E402
from assembler.config import get_settings  # noqa: E402
from assembler.order import ORDERINGS  # noqa: E402
from assembler.scoring import BM25Scorer, ScoringParams, UtilityScorer  # noqa: E402
from assembler.tokenizer import (  # noqa: E402
    Tokenizer,
    default_tokenizer,
    get_tokenizer,  # noqa: E402
)
from eval.llm import CachedLLM, make_llm  # noqa: E402
from eval.make_sessions import DATA_DIR, Session, load_sessions, load_splits  # noqa: E402
from service.core import AssembleError  # noqa: E402
from ui.inspect_core import (  # noqa: E402
    BASELINES,
    BUDGET_PRESETS,
    DEFAULT_SYSTEM_PROMPT,
    DOC_CHUNK_TOKENS,
    DOC_TYPES,
    EXAMPLE_QUESTION,
    EXAMPLE_ROWS,
    METHOD_HELP,
    METHODS,
    OVERHEAD,
    PLAYGROUND_SOURCES,
    REASON_HELP,
    SOURCE_ORDER,
    TABLE_COLUMNS,
    Answer,
    DocumentError,
    Inspection,
    Step,
    ask_model,
    auto_system_prompt,
    budget_plan_rows,
    doc_stem,
    document_rows,
    document_title,
    error_parts,
    evidence_counts,
    filter_sessions,
    inspect_session,
    method_name,
    pipeline_steps,
    plan_summary,
    playground_body,
    read_document,
    rows_from_session,
    run_playground,
    session_label,
    verdict,
)

# Categorical slots 1-6 of the validated reference palette, in fixed order (light, dark);
# the template overhead is a neutral grey. Colour follows the source in every chart.
LIGHT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#9c9c9c"]
DARK = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#6b6b6b"]
SOURCES = [*SOURCE_ORDER, OVERHEAD]

st.set_page_config(page_title="Context Assembler", layout="wide", initial_sidebar_state="collapsed")


def bm25_only() -> bool:
    """BM25 alone when asked to, or when sentence-transformers is not installed (hosted app)."""
    return (os.environ.get("ASSEMBLER_SCORER", "default") == "bm25"
            or importlib.util.find_spec("sentence_transformers") is None)  # fmt: skip


def scoring_label() -> str:
    if bm25_only():
        return "keyword matching (BM25)"
    return "keyword matching (BM25) plus meaning similarity (MiniLM embeddings)"


@st.cache_resource(show_spinner="Loading tokenizer and scorer...")
def resources() -> tuple[Tokenizer, UtilityScorer]:
    tok = default_tokenizer()
    if bm25_only():
        return tok, UtilityScorer(relevance=BM25Scorer())
    return tok, ScoringParams().build(get_settings().CACHE_DIR)


SESSIONS_FILE = DATA_DIR / "sessions.jsonl"
FIXTURE_FILE = ROOT / "tests" / "fixtures" / "sessions5.jsonl"


@st.cache_resource(show_spinner="Loading sessions...")
def sessions_and_splits() -> tuple[list[Session], dict[str, str], bool]:
    """The 600 sessions, or the 5 committed fixture sessions when the data is not built yet."""
    tok, _ = resources()
    full = SESSIONS_FILE.exists()
    sessions = load_sessions(SESSIONS_FILE if full else FIXTURE_FILE, tok)
    sp = load_splits()
    split_of = {h: "dev" for h in sp["dev"]} | {h: "test" for h in sp["test"]}
    return sessions, split_of, full


def run(session: Session, budget: int, method: str, ordering: str) -> Inspection:
    tok, scorer = resources()
    key = (session.session_id, budget, method, ordering)
    cache = st.session_state.setdefault("runs", {})
    if key not in cache:
        cache[key] = inspect_session(session, budget, method, tok, scorer, ordering)
    out: Inspection = cache[key]
    return out


def colours() -> list[str]:
    dark = st.context.theme.type == "dark" if hasattr(st.context, "theme") else False
    return DARK if dark else LIGHT


def stacked_bar(rows: list[dict[str, object]], budget: int, selected: str) -> alt.LayerChart:
    df = pd.DataFrame(rows)
    order = {s: i for i, s in enumerate(SOURCES)}
    df["o"] = df["source"].map(order)
    base = alt.Chart(df)
    bars = base.mark_bar(height=18, cornerRadius=2, stroke="white", strokeWidth=2).encode(
        y=alt.Y(
            "method:N",
            sort=list(dict.fromkeys(df["method"])),
            title=None,
            # Streamlit's theme turns on labelOverlap and labelFlush with labelLimit=100,
            # which hid some method names; every row keeps its label.
            axis=alt.Axis(labelOverlap=False, labelFlush=False, labelLimit=0),
        ),
        x=alt.X("sum(tokens):Q", title="prompt tokens", scale=alt.Scale(domainMax=budget)),
        color=alt.Color(
            "source:N",
            scale=alt.Scale(domain=SOURCES, range=colours()),
            legend=alt.Legend(orient="top", title=None),
        ),
        order=alt.Order("o:Q"),
        opacity=alt.condition(alt.datum.method == selected, alt.value(1.0), alt.value(0.45)),
        tooltip=["method", "source", "tokens"],
    )
    rule = (
        alt.Chart(pd.DataFrame({"budget": [budget]}))
        .mark_rule(strokeDash=[4, 4], color="#666666")
        .encode(x="budget:Q")
    )
    return (bars + rule).properties(height=46 * df["method"].nunique())


def plan_chart(rows: list[dict[str, object]]) -> alt.Chart:
    df = pd.DataFrame(rows).melt("source", var_name="kind", value_name="tokens")
    return (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=3)
        .encode(
            y=alt.Y("source:N", sort=list(SOURCE_ORDER), title=None),
            yOffset="kind:N",
            x=alt.X("tokens:Q", title="tokens"),
            color=alt.Color(
                "kind:N",
                scale=alt.Scale(domain=["quota", "used"], range=["#b8b8b8", colours()[0]]),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=["source", "kind", "tokens"],
        )
        .properties(height=220)
    )


def prompt_html(ins: Inspection) -> str:
    pal = dict(zip(SOURCES, colours(), strict=True))
    parts = []
    for seg in ins.segments:
        badge = f" · <b>{seg.gold}</b>" if seg.gold else ""
        act = "" if seg.action == "kept" else f" · {seg.action}"
        parts.append(
            f"<div style='border-left:4px solid {pal.get(seg.source, '#9c9c9c')};"
            "padding:4px 10px;margin:6px 0'>"
            f"<div style='font-size:12px;opacity:.75'>#{seg.position} · {seg.source} · "
            f"{html.escape(seg.item_id)} · {seg.tokens} tok{act}{badge}</div>"
            "<pre style='white-space:pre-wrap;margin:2px 0;font-size:12.5px'>"
            f"{html.escape(seg.text)}</pre></div>"
        )
    return "".join(parts)


# sidebar: the request
def show_inspector() -> bool:
    """The Research inspector is for local research use: shown when the full evaluation
    sessions are built here (``data/sessions.jsonl``, never committed, so never on the hosted
    app); ``SHOW_INSPECTOR=1`` or ``0`` overrides."""
    flag = os.environ.get("SHOW_INSPECTOR", "").strip()
    return flag == "1" if flag in ("0", "1") else SESSIONS_FILE.exists()


SHOW_INSPECTOR = show_inspector()
session: Session | None = None
if SHOW_INSPECTOR:
    sessions, split_of, full_data = sessions_and_splits()
    with st.sidebar:
        st.caption("Settings for the **Research inspector** tab.")
        with st.expander("Filter test cases"):
            split = st.radio(
                "Data split",
                ["test", "dev", "all"] if full_data else ["all", "test", "dev"],
                horizontal=True,
                help="test: held out for the final results · dev: used while tuning",
            )
            kind = st.selectbox(
                "Question type",
                ["all", "bridge", "comparison", "follow_up"],
                help="bridge: needs two linked facts · comparison: compares two things · "
                "follow_up: a follow-up question in a conversation",
            )
        pool = filter_sessions(sessions, split_of, split, kind)
        session: Session | None = None
        if pool:
            session = st.selectbox(
                f"Test case ({len(pool)})",
                pool,
                format_func=lambda s: session_label(s, split_of.get(s.gold.hotpot_id, "?")),
            )
        else:
            st.warning("No test case matches this filter.")
        preset = st.select_slider(
            "Prompt budget (tokens)",
            options=[*BUDGET_PRESETS, "custom"],
            value=BUDGET_PRESETS[0],
            help="How much of the context may go into the prompt. Smaller is harder.",
        )
        budget = (
            int(st.number_input("Custom budget", 300, 32000, 3000, step=100))
            if preset == "custom"
            else int(preset)
        )
        method = st.selectbox(
            "Method",
            METHODS,
            index=METHODS.index("adaptive"),
            format_func=method_name,
            help="\n".join(f"- **{method_name(m)}**: {METHOD_HELP[m]}" for m in METHODS),
        )
        compare = st.toggle("Compare all methods", value=True)
        with st.expander("More options"):
            ordering = st.selectbox(
                "Ordering",
                sorted(ORDERINGS),
                index=sorted(ORDERINGS).index("edges"),
                help="Where the most useful parts go in the prompt (edges: at the start and end, "
                "where models pay most attention). Does not apply to the simple methods.",
            )


def dropped_table(rows: list[dict[str, object]], height: int = 360) -> None:
    """Dropped items; rows taller than 64 px let Streamlit's grid wrap the "why" text."""
    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        width="stretch",
        height=height,
        row_height=68,
        column_config={"why": st.column_config.TextColumn("why", width="large")},
    )


def inspector_tab(session: Session | None) -> None:
    st.markdown(
        "Replays test cases from **HotpotQA**, the benchmark the engine was evaluated on. Each "
        "case has a question, far more context than fits in the prompt, and a known correct "
        "answer used only for grading. Pick a case and a budget in the sidebar (**>** at the "
        "top left) and see whether the evidence needed for the answer survived."
    )
    if not full_data:
        st.caption(
            "Showing the 5 example cases: the full set of 600 is not built here "
            "(`make data sessions`)."
        )
    if session is None:
        st.warning("No test case matches the sidebar filter.")
        return
    try:
        ins = run(session, budget, method, ordering)
    except Exception as exc:  # e.g. pinned items larger than a tiny custom budget
        st.error(f"Assembly failed: {exc}")
        return
    r = ins.result
    g = session.gold
    items = session.request.items

    with st.container(border=True):
        st.markdown(f"**Question:** {session.request.query}")
        st.markdown(f"**Correct answer:** {g.answer}")
        st.caption("The correct answer is only used for grading; the engine never sees it. "
                   "Questions are machine-generated, so some read oddly.")  # fmt: skip
    kept, total = evidence_counts(ins)
    c = st.columns(3)
    c[0].metric("Context available", f"{sum(it.token_count for it in items):,} tokens",
                help=f"{len(items)} pieces: conversation, notes about the user, documents "
                "and tool output.")  # fmt: skip
    c[1].metric("Fits in the prompt", f"{r.used_tokens:,} of {r.budget:,} tokens",
                help="The prompt budget chosen in the sidebar.")  # fmt: skip
    c[2].metric("Evidence kept", f"{kept} of {total}",
                help="The paragraphs and notes needed to answer (known from the benchmark) "
                "that made it into the prompt.")  # fmt: skip
    level, text = verdict(ins)
    getattr(st, level)(f"**{method_name(method)}:** {text}")

    if compare:
        st.markdown("#### How do the methods compare on this case?")
        rows = []
        for m in METHODS:
            other = run(session, budget, m, ordering)
            k, t = evidence_counts(other)
            rows.append({"Method": method_name(m), "Evidence kept (%)": 100 * k / t if t else 100,
                         "Evidence kept": f"{k} of {t}",
                         "Tokens used": other.result.used_tokens,
                         "How it works": METHOD_HELP.get(m, "")})  # fmt: skip
        st.dataframe(
            pd.DataFrame(rows), hide_index=True, width="stretch",
            column_config={
                "Evidence kept (%)": st.column_config.ProgressColumn(
                    "Evidence kept", min_value=0, max_value=100, format="%.0f%%"),
                "Evidence kept": st.column_config.TextColumn(""),
                "How it works": st.column_config.TextColumn(width="large"),
            },
        )  # fmt: skip

    st.markdown(f"#### What was left out, and why ({len(ins.dropped)} pieces)")
    lost = [str(d["id"]) for d in ins.dropped if d["gold"]]
    if lost:
        st.warning(f"Evidence left out: {', '.join(lost)} (listed first below).")
    if ins.dropped:
        st.dataframe(
            pd.DataFrame([{"Piece": d["id"], "Kind": d["source"], "Tokens": d["tokens"],
                           "Evidence?": "yes" if d["gold"] else "", "Why": d["why"]}
                          for d in ins.dropped]),
            hide_index=True, width="stretch", height=300, row_height=68,
            column_config={"Why": st.column_config.TextColumn(width="large")},
        )  # fmt: skip
    with st.expander("See the prompt the model would get"):
        st.caption("In the order the model reads it; evidence is marked.")
        with st.container(height=520):
            st.html(prompt_html(ins))

    with st.expander("Details for researchers"):
        d = st.columns(4)
        d[0].metric("Reserved for the answer", f"{r.reserved_output} tokens")
        d[1].metric("Assembly time", f"{r.latency_ms:.0f} ms")
        d[2].metric("Evidence sentences kept", f"{ins.recall['sentence_recall']:.0%}")
        d[3].metric("Relevant memory kept", f"{ins.recall['memory_recall']:.0%}")
        st.caption(f"Case #{session.index}: type {g.type}, {g.session_type}; ordering "
                   f"{ordering}.")  # fmt: skip

        st.markdown("**Tokens per source**")
        methods = METHODS if compare else (method,)
        bars, table = [], []
        for m in methods:
            other = run(session, budget, m, ordering)
            bars += [{"method": m, "source": s, "tokens": n}
                     for s, n in other.per_source.items() if n]  # fmt: skip
            table.append({"method": m, **other.per_source, "used": other.result.used_tokens,
                          "gold paragraphs kept": other.recall["paragraph_recall"]})  # fmt: skip
        st.altair_chart(stacked_bar(bars, budget, method), width="stretch")
        st.dataframe(pd.DataFrame(table).set_index("method"), width="stretch")

        st.markdown("**Budget plan**")
        plan = plan_summary(ins)
        if plan:
            st.altair_chart(plan_chart(budget_plan_rows(ins)), width="stretch")
            exp = plan["explanation"] or {}
            need = exp.get("need", {})
            st.markdown(
                f"- Reserved output: **{plan['reserved_output']}** "
                f"({(plan['reserve'] or {}).get('answer_type', '?')})\n"
                f"- Pinned: **{plan['pinned_tokens']}**, safety margin "
                f"**{plan['safety_margin']}**, left for scored items "
                f"**{plan['available_for_scored']}**\n"
                + (f"- Classified need: **{need.get('need')}** (cues: "
                   f"{', '.join(need.get('cues', [])) or 'none'})\n" if need else "")
                + (f"- Relevance floor: {exp['relevance_floor']}\n"
                   if "relevance_floor" in exp else "")
            )  # fmt: skip
            st.json(exp, expanded=False)
        else:
            st.info("Simple methods have no budget plan: they keep items in a fixed order "
                    "until full.")  # fmt: skip

        if ins.dropped:
            st.markdown("**Dropped items with scores and reason codes**")
            df = pd.DataFrame(ins.dropped)
            reasons = st.multiselect("Reason", sorted(df["reason"].unique()))
            if reasons:
                df = df[df["reason"].isin(reasons)]
            dropped_table(df.to_dict("records"))
        st.markdown("**Reason codes**")
        st.markdown("\n".join(f"- `{k}`: {v}" for k, v in REASON_HELP.items()))
        st.markdown("**Included items (manifest)**")
        st.dataframe(pd.DataFrame(ins.included), hide_index=True, width="stretch")
        if ins.trace:
            st.markdown(f"**Full trace** ({r.trace_id})")
            st.json(ins.trace, expanded=False)


# Playground

QWEN = "hf:Qwen/Qwen2.5-3B-Instruct"
HAS_TRANSFORMERS = importlib.util.find_spec("transformers") is not None


@st.cache_data(ttl=30, show_spinner=False)
def model_available() -> bool:
    """Is a local Ollama answering? Not on the hosted app, where "Ask" is then switched off."""
    host = os.environ.get("OLLAMA_HOST") or "http://localhost:11434"
    try:
        with urllib.request.urlopen(f"{host}/api/version", timeout=1):  # noqa: S310
            return True
    except OSError:
        return False


def token_counters() -> list[str]:
    """Tokenizers to offer, the default first: Qwen's (equal to Ollama's count) when the model
    can answer here, else the configured one."""
    names = [resources()[0].name]
    if HAS_TRANSFORMERS:
        names = [QWEN, *names] if model_available() else [*names, QWEN]
    return list(dict.fromkeys(names))


ANSWER_MODEL = "ollama:qwen2.5:3b-instruct"
BASELINE = "truncate_oldest"


@st.cache_resource(show_spinner="Loading tokenizer...")
def playground_tokenizer(name: str) -> Tokenizer:
    return get_tokenizer(name)


@st.cache_resource
def answer_llm() -> CachedLLM:
    """The eval's client and disk cache (``CACHE_DIR/llm``): an answer already computed for
    the same prompt and reserve is reused, here and in ``eval.run_eval``."""
    cache = get_settings().CACHE_DIR
    return make_llm(ANSWER_MODEL, cache if cache.is_absolute() else ROOT / cache)


def _load_session(s: Session) -> None:
    system, question, rows = rows_from_session(s)
    _set_inputs(question, system, rows)
    st.session_state.pg_auto_sys = False  # keep the session's own system prompt


def _load_example() -> None:
    _set_inputs(EXAMPLE_QUESTION, DEFAULT_SYSTEM_PROMPT, [dict(r) for r in EXAMPLE_ROWS])


def _set_inputs(question: str, system: str, rows: list[dict[str, object]]) -> None:
    ss = st.session_state
    ss.pg_question, ss.pg_system = question, system
    ss.pg_auto_sys = True
    ss.pg_docs = {}  # uploader file id -> {"name", "stem", "title", "chunks"}
    ss.pg_rows = pd.DataFrame(rows, columns=list(TABLE_COLUMNS))
    ss.pg_table_v = ss.get("pg_table_v", 0) + 1  # a new editor key drops the old edits
    ss.pg_files_v = ss.get("pg_files_v", 0) + 1  # and a new uploader key clears its files
    for k in ("pg_live", "pg_out", "pg_answers", "pg_upload_errors"):
        ss.pop(k, None)


def manifest_rows(ins: Inspection) -> list[dict[str, object]]:
    kept = [
        {"id": d["id"], "source": d["source"], "action": d["action"], "tokens": d["tokens"],
         "score": d["score"], "reason": d["reason"], "why": REASON_HELP.get(str(d["reason"]), "")}
        for d in ins.included
    ]  # fmt: skip
    dropped = [
        {"id": d["id"], "source": d["source"], "action": "dropped", "tokens": d["tokens"],
         "score": d["score"], "reason": d["reason"], "why": d["why"]}
        for d in ins.dropped
    ]  # fmt: skip
    return kept + dropped


def show_result(ins: Inspection) -> None:
    r = ins.result
    c = st.columns(3)
    c[0].metric("Used / budget", f"{r.used_tokens:,} / {r.budget:,}")
    c[1].metric("Reserved output", r.reserved_output)
    n_comp = sum(d["action"] == "compressed" for d in ins.included)
    c[2].metric("Kept / compressed / dropped", f"{len(ins.included) - n_comp} / {n_comp} / "
                f"{len(ins.dropped)}")  # fmt: skip
    st.markdown("**Final rendered prompt** (exact text; copy button at the top right)")
    st.code(r.prompt_text, language=None, height=360)
    st.markdown("**Items**")
    dropped_table(manifest_rows(ins), height=300)


def _turn_of(v: object) -> int:
    try:
        return int(float(v))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0


EXAMPLE_IDS = {str(r["id"]) for r in EXAMPLE_ROWS}


def sync_uploads(files: list[object]) -> None:
    """Keep the table in step with the uploader: chunk new files into ``retrieval`` rows and
    drop the rows of files that were removed. The first document replaces the example."""
    ss = st.session_state
    docs: dict[str, dict[str, object]] = ss.setdefault("pg_docs", {})
    current = {f.file_id: f for f in files}  # type: ignore[attr-defined]
    removed = [fid for fid in docs if fid not in current]
    added = [f for fid, f in current.items() if fid not in docs]
    if not removed and not added:
        return
    rows = ss.get("pg_live") or ss.pg_rows.to_dict("records")
    gone = {docs.pop(fid)["stem"] for fid in removed}
    first = not any(d["stem"] for d in docs.values()) and bool(added)
    rows = [r for r in rows
            if not (r.get("source") == "retrieval" and doc_stem(str(r.get("id"))) in gone)
            and not (first and str(r.get("id")) in EXAMPLE_IDS)]  # fmt: skip
    if not added and not rows and not any(d["stem"] for d in docs.values()):
        _load_example()  # the last document was removed: back to the example
        return
    if first and ss.get("pg_question") == EXAMPLE_QUESTION:
        ss.pg_question = ""
    turn = max((_turn_of(r.get("created_at")) for r in rows), default=0)
    tok = playground_tokenizer(ss.get("pg_tok") or token_counters()[0])
    size = int(ss.get("pg_chunk", DOC_CHUNK_TOKENS))
    errors = []
    for f in added:
        name = f.name  # type: ignore[attr-defined]
        entry: dict[str, object] = {"name": name, "stem": None, "title": name, "chunks": 0}
        try:
            text = read_document(name, f.getvalue())  # type: ignore[attr-defined]
            new = document_rows(name, text, tok, size, turn,
                                taken_ids=[str(r.get("id")) for r in rows])  # fmt: skip
            if new:
                entry.update(stem=doc_stem(new[0]["id"]), title=document_title(name, text),
                             chunks=len(new))  # fmt: skip
                rows += new
            else:
                errors.append(f"{name}: no text found (a scanned PDF has no text layer)")
        except DocumentError as exc:
            errors.append(str(exc))
        docs[f.file_id] = entry  # type: ignore[attr-defined]
    ss.pg_upload_errors = errors
    ss.pg_rows = pd.DataFrame(rows, columns=list(TABLE_COLUMNS))
    ss.pg_table_v = ss.get("pg_table_v", 0) + 1
    ss.pg_auto_sys = True
    for k in ("pg_live", "pg_out", "pg_answers"):
        ss.pop(k, None)


def context_table() -> pd.DataFrame:
    ss = st.session_state
    edited = st.data_editor(
        ss.pg_rows,
        key=f"pg_table_{ss.get('pg_table_v', 0)}",
        num_rows="dynamic",
        hide_index=True,
        width="stretch",
        column_config={
            "id": st.column_config.TextColumn("id", help="Blank: an id is made up"),
            "source": st.column_config.SelectboxColumn(
                "source", options=list(PLAYGROUND_SOURCES), required=True, default="retrieval"
            ),
            "role": st.column_config.TextColumn(
                "role", help="history: user or assistant · tool: the tool's name"
            ),
            "content": st.column_config.TextColumn("content", width="large"),
            "created_at": st.column_config.NumberColumn(
                "created_at",
                help="Turn number; higher is newer",
                min_value=0,
                step=1,
                format="%d",
                default=0,
            ),  # fmt: skip
            "compressible": st.column_config.CheckboxColumn("compressible", default=False),
        },
    )
    ss.pg_live = edited.to_dict("records")  # the next upload builds on these edits
    return edited


def method_title(method: str) -> str:
    return f"Baseline: {method}" if method in BASELINES else f"Context Assembler ({method})"


STEP_ICON = {"done": ":material/check_circle:", "skipped": ":material/remove_circle:",
             "failed": ":material/error:"}  # fmt: skip


def show_method(ins: Inspection, answer: object, steps: list[Step]) -> None:
    st.markdown(f"#### {method_title(ins.method)}")
    if isinstance(answer, Answer):
        st.markdown("**Answer**")
        st.success(answer.text or "(empty answer)")
    st.markdown("**What happened**")
    st.markdown("\n".join(f"{i}. {STEP_ICON[s.status]} **{s.title}.** {s.detail}"
                           for i, s in enumerate(steps, 1)))  # fmt: skip
    st.markdown("**Which parts went into the prompt, and which were left out**")
    dropped_table(manifest_rows(ins), height=300)
    with st.expander("Exact prompt sent to the model"):
        st.code(ins.result.prompt_text, language=None, height=360)
    if isinstance(answer, Answer):
        with st.expander("Token check"):
            c = st.columns(2)
            c[0].metric(
                "Prompt tokens counted by the model",
                "n/a" if answer.prompt_tokens is None else f"{answer.prompt_tokens:,}",
            )
            c[1].metric("Prompt tokens counted by us", f"{answer.used_tokens:,}")


def playground_tab(session: Session | None) -> None:
    ss = st.session_state
    if "pg_rows" not in ss:
        _load_example()
    if "pg_system" in ss:
        ss.pg_system = ss.pg_system  # keep the hand-written prompt while its box is hidden

    st.markdown(
        "Upload documents, ask a question, and see which parts of them the Context Assembler "
        "fits into the model's limited prompt, and what the model answers."
    )

    # 1. documents
    st.subheader("1. Add your documents")
    files = st.file_uploader(
        "PDF, Markdown or text files. They are split into chunks; only the relevant chunks go "
        "into the prompt.",
        type=list(DOC_TYPES), accept_multiple_files=True,
        key=f"pg_files_{ss.get('pg_files_v', 0)}",
    )  # fmt: skip
    sync_uploads(files or [])
    for e in ss.get("pg_upload_errors", []):
        st.error(e)
    loaded = [d for d in ss.get("pg_docs", {}).values() if d["stem"]]
    if loaded:
        st.success("Ready: " + " · ".join(f"**{d['title']}** ({d['chunks']} chunks)"
                                          for d in loaded))  # fmt: skip
    else:
        st.info("No documents yet: the built-in example (a question about France) is used "
                "until you add one.")  # fmt: skip

    # 2. question
    st.subheader("2. Ask a question")
    st.text_area("Your question", key="pg_question", height=80,
                 placeholder="e.g. How is the Congestion Index calculated?")  # fmt: skip
    b = st.columns([1, 5])
    can_answer = model_available()
    go = b[0].button("Ask" if can_answer else "Build prompt", type="primary", width="stretch")
    if can_answer:
        b[1].caption(
            "Picks the parts of your documents most relevant to the question, fits them into "
            f"the prompt budget, and sends that prompt to {ANSWER_MODEL}. Steps and timing "
            "are shown below."
        )
    else:
        b[1].caption(
            "Picks the parts of your documents most relevant to the question and fits them "
            "into the prompt budget. Model answers are off in this online version (no model "
            "is installed here); run the app locally with Ollama to get them."
        )
    results_box = st.container()

    # options, collapsed: they are read before the buttons are acted on below
    with st.expander("Documents and other context (table)"):
        st.caption(
            "One row per chunk. Add, edit or delete rows; empty rows are skipped. Token counts "
            "are always computed, never read from here."
        )
        edited = context_table()
        e = st.columns([1, 1, 3])
        e[0].button("Start over with the example", on_click=_load_example)
        if SHOW_INSPECTOR:
            e[1].button(
                "Load the sidebar's HotpotQA session", on_click=_load_session,
                args=(session,), disabled=session is None,
                help="Research data: copies the session picked in the sidebar into the inputs.",
            )  # fmt: skip
    with st.expander("System prompt"):
        auto_sys = st.toggle(
            "Write it automatically", key="pg_auto_sys",
            help="Built from the documents in the table, the other kinds of context present "
            "and the question. Turn off to write your own.",
        )  # fmt: skip
        if auto_sys:
            system = auto_system_prompt(
                edited.to_dict("records"),
                ss.pg_question,
                {str(d["stem"]): str(d["title"]) for d in loaded},
            )
            st.code(system, language=None, wrap_lines=True)
        else:
            system = st.text_area("System prompt (always included)", key="pg_system", height=150)
    with st.expander("Settings"):
        s = st.columns(3)
        pg_budget = s[0].slider("Prompt budget (tokens)", 100, 8000, 1000, step=50,
                                key="pg_budget")  # fmt: skip
        pg_policy = s[1].selectbox(
            "Policy", list(POLICIES), index=list(POLICIES).index("adaptive"), key="pg_policy"
        )
        orders = sorted(ORDERINGS)
        pg_order = s[2].selectbox("Ordering", orders, index=orders.index("edges"),
                                  key="pg_ordering")  # fmt: skip
        s = st.columns(3)
        auto = s[0].toggle("Automatic answer length", value=True, key="pg_auto_reserve",
                           help="Tokens kept free for the answer.")  # fmt: skip
        reserve = None if auto else int(s[0].number_input("Answer tokens", 0, 4000, 128,
                                                           step=16, key="pg_reserve"))  # fmt: skip
        s[1].number_input(
            "Chunk size for new uploads (tokens)", 50, 2000, DOC_CHUNK_TOKENS, step=50,
            key="pg_chunk",
        )  # fmt: skip
        tok_names = token_counters()
        tok_name = s[2].selectbox(
            "Count tokens with", tok_names, key="pg_tok",
            help=f"{QWEN} matches the answering model, so our count equals Ollama's.",
        )  # fmt: skip
        prompt_only = st.checkbox(
            "Only build the prompt (don't ask the model)", key="pg_prompt_only",
            disabled=not can_answer,
            help="Faster: shows what would be sent, without waiting for an answer.",
        )  # fmt: skip
        pg_compare = st.checkbox(f"Also show the simple baseline ({BASELINE}) side by side",
                                 key="pg_compare")  # fmt: skip

    asking = can_answer and not prompt_only
    if go:
        ss.pop("pg_answers", None)
        with results_box, st.status("Working on your question...", expanded=True) as status:
            try:
                st.write("Ranking the parts of your documents and fitting the best into "
                         f"{pg_budget:,} tokens...")  # fmt: skip
                tok = playground_tokenizer(tok_name)
                body = playground_body(ss.pg_question, system, edited.to_dict("records"),
                                       pg_budget, pg_policy, pg_order, reserve)  # fmt: skip
                _, scorer = resources()
                out = {"main": run_playground(body, pg_policy, tok, scorer)}
                if pg_compare:
                    out["base"] = run_playground(body, BASELINE, tok, scorer)
                ss.pg_out = out
                if asking:
                    answers = ss.setdefault("pg_answers", {})
                    for ins in out.values():
                        st.write(f"Asking {ANSWER_MODEL} ({method_title(ins.method)}): this "
                                 "can take 30-60 s on a laptop...")  # fmt: skip
                        answers[ins.method] = ask_model(ins.result, answer_llm())
                status.update(label="Done", state="complete", expanded=False)
            except AssembleError as exc:
                ss.pg_out = {"error": error_parts(exc)}
                status.update(label="Could not build the prompt", state="error",
                              expanded=False)  # fmt: skip

    with results_box:
        out = ss.get("pg_out")
        if not out:
            return
        if "error" in out:
            code, message = out["error"]
            st.error(f"**{code}**: {message}")
            return
        results: list[Inspection] = [out["main"]] + ([out["base"]] if "base" in out else [])
        answers: dict[str, object] = ss.get("pg_answers", {})
        not_asked = (
            "Model answers are off in this online version." if not can_answer
            else "You chose to only build the prompt (Settings)." if prompt_only
            else "Click Ask to get an answer."
        )  # fmt: skip
        st.divider()
        cols = st.columns(len(results))
        for col, ins in zip(cols, results, strict=True):
            with col:
                answer = answers.get(ins.method)
                steps = pipeline_steps(ins, scoring_label(), answer,  # type: ignore[arg-type]
                                       ANSWER_MODEL, not_asked)  # fmt: skip
                show_method(ins, answer, steps)
        with st.expander("Tokens per source (chart)"):
            bars = [{"method": i.method, "source": src, "tokens": n}
                    for i in results for src, n in i.per_source.items() if n]  # fmt: skip
            st.altair_chart(stacked_bar(bars, results[0].budget, results[0].method),
                            width="stretch")  # fmt: skip
        st.divider()


if SHOW_INSPECTOR:
    playground, inspector = st.tabs(["Ask your documents", "Research inspector"])
    with playground:
        playground_tab(session)
    with inspector:
        inspector_tab(session)
else:
    playground_tab(session)
