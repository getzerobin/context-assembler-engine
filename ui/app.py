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
    METHODS,
    MIN_FREE_GB,
    OVERHEAD,
    PLAYGROUND_SOURCES,
    REASON_HELP,
    SOURCE_ORDER,
    TABLE_COLUMNS,
    Answer,
    DocumentError,
    Inspection,
    ask_model,
    auto_system_prompt,
    budget_plan_rows,
    doc_stem,
    document_rows,
    document_title,
    error_parts,
    filter_sessions,
    inspect_session,
    plan_summary,
    playground_body,
    read_document,
    rows_from_session,
    run_playground,
    session_label,
)

# Categorical slots 1-6 of the validated reference palette, in fixed order (light, dark);
# the template overhead is a neutral grey. Colour follows the source in every chart.
LIGHT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#9c9c9c"]
DARK = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#6b6b6b"]
SOURCES = [*SOURCE_ORDER, OVERHEAD]

st.set_page_config(page_title="Context Assembler", layout="wide", initial_sidebar_state="collapsed")


@st.cache_resource(show_spinner="Loading tokenizer and scorer...")
def resources() -> tuple[Tokenizer, UtilityScorer]:
    tok = default_tokenizer()
    # BM25 alone when asked to, or when sentence-transformers is not installed (the hosted app)
    if (os.environ.get("ASSEMBLER_SCORER", "default") == "bm25"
            or importlib.util.find_spec("sentence_transformers") is None):  # fmt: skip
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
sessions, split_of, full_data = sessions_and_splits()
with st.sidebar:
    st.caption("Settings for the **Research inspector** tab (HotpotQA sessions).")
    st.header("Session")
    split = st.radio(
        "Split", ["test", "dev", "all"] if full_data else ["all", "test", "dev"], horizontal=True
    )
    kind = st.selectbox("Slice", ["all", "bridge", "comparison", "follow_up"])
    pool = filter_sessions(sessions, split_of, split, kind)
    session: Session | None = None
    if pool:
        session = st.selectbox(
            f"Session ({len(pool)})",
            pool,
            format_func=lambda s: session_label(s, split_of.get(s.gold.hotpot_id, "?")),
        )
    else:
        st.warning("No session matches this filter.")
    st.header("Inspector")
    preset = st.select_slider(
        "Budget", options=[*BUDGET_PRESETS, "custom"], value=BUDGET_PRESETS[0]
    )
    budget = (
        int(st.number_input("Custom budget", 300, 32000, 3000, step=100))
        if preset == "custom"
        else int(preset)
    )
    method = st.selectbox("Policy / method", METHODS, index=METHODS.index("adaptive"))
    ordering = st.selectbox("Ordering", sorted(ORDERINGS), index=sorted(ORDERINGS).index("edges"))
    compare = st.toggle("Compare all methods", value=True)
    st.caption(
        "Policies are ours; `truncate_oldest` and `arrival_order_fill` are the baselines "
        "(ordering does not apply to them). The Ask your documents tab has its own settings "
        "and can load the session picked here."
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
    if not full_data:
        st.info(
            "Showing the 5 test-fixture sessions: `data/sessions.jsonl` is not built. "
            "Run `make data sessions` (downloads HotpotQA, no LLM) for all 600."
        )
    if session is None:
        st.warning("No session matches the sidebar filter.")
        return
    try:
        ins = run(session, budget, method, ordering)
    except Exception as exc:  # e.g. pinned items larger than a tiny custom budget
        st.error(f"Assembly failed: {exc}")
        return
    r = ins.result
    g = session.gold
    st.subheader(session.request.query)
    st.caption(
        f"Gold answer (eval only): **{g.answer}** · type {g.type} · {g.session_type} · "
        f"{len(session.request.items)} candidate items, "
        f"{sum(it.token_count for it in session.request.items):,} tokens"
    )

    c = st.columns(6)
    c[0].metric("Used / budget", f"{r.used_tokens:,} / {r.budget:,}")
    c[1].metric("Reserved output", r.reserved_output)
    c[2].metric("Assembly latency", f"{r.latency_ms:.0f} ms")
    c[3].metric("Gold paragraphs kept", f"{ins.recall['paragraph_recall']:.0%}")
    c[4].metric("Gold sentences kept", f"{ins.recall['sentence_recall']:.0%}")
    c[5].metric("Relevant memory kept", f"{ins.recall['memory_recall']:.0%}")

    st.markdown("#### Tokens per source")
    methods = METHODS if compare else (method,)
    rows, table = [], []
    for m in methods:
        other = run(session, budget, m, ordering)
        rows += [{"method": m, "source": s, "tokens": n} for s, n in other.per_source.items() if n]
        table.append({"method": m, **other.per_source, "used": other.result.used_tokens,
                      "gold paragraphs kept": other.recall["paragraph_recall"]})  # fmt: skip
    st.altair_chart(stacked_bar(rows, budget, method), width="stretch")
    with st.expander("Table view"):
        st.dataframe(pd.DataFrame(table).set_index("method"), width="stretch")

    left, right = st.columns([3, 2])
    with left:
        st.markdown(f"#### Ordered prompt ({len(ins.segments)} items)")
        with st.container(height=640):
            st.html(prompt_html(ins))
    with right:
        st.markdown("#### Budget plan")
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
            with st.expander("Full plan explanation"):
                st.json(exp)
        else:
            st.info("Baselines have no budget plan: they keep items in a fixed order until full.")

        st.markdown(f"#### Dropped ({len(ins.dropped)})")
        if ins.dropped:
            df = pd.DataFrame(ins.dropped)
            reasons = st.multiselect("Reason", sorted(df["reason"].unique()))
            if reasons:
                df = df[df["reason"].isin(reasons)]
            dropped_table(df.to_dict("records"))
            lost = [d["id"] for d in ins.dropped if d["gold"]]
            if lost:
                st.warning(f"Dropped ground-truth items: {', '.join(lost)}")
        with st.expander("What the reasons mean"):
            st.markdown("\n".join(f"- `{k}`: {v}" for k, v in REASON_HELP.items()))

    with st.expander("Included items (manifest)"):
        st.dataframe(pd.DataFrame(ins.included), hide_index=True, width="stretch")
    if ins.trace:
        with st.expander(f"Full trace ({r.trace_id})"):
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


def show_answer(out: object) -> None:
    if out is None:
        return
    if isinstance(out, Answer):
        st.success(out.text or "(empty answer)")
        c = st.columns(3)
        c[0].metric("Prompt tokens (Ollama)", "n/a" if out.prompt_tokens is None
                    else f"{out.prompt_tokens:,}")  # fmt: skip
        c[1].metric("Used tokens (ours)", f"{out.used_tokens:,}")
        took = f"{out.seconds:.1f} s"
        if out.cached and out.model_seconds is not None:
            took = f"cached ({out.model_seconds:.1f} s originally)"
        c[2].metric("Time", took)
    else:
        st.warning(out.message)  # type: ignore[attr-defined]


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


def show_method(ins: Inspection, answer: object) -> None:
    st.markdown(f"#### {method_title(ins.method)}")
    if answer is not None:
        show_answer(answer)
    r = ins.result
    n_comp = sum(d["action"] == "compressed" for d in ins.included)
    c = st.columns(3)
    c[0].metric("Prompt tokens / budget", f"{r.used_tokens:,} / {r.budget:,}")
    c[1].metric("Parts kept", f"{len(ins.included)}", help=f"{n_comp} of them compressed")
    c[2].metric("Parts left out", f"{len(ins.dropped)}")
    st.markdown("**What went into the prompt, and what was left out**")
    dropped_table(manifest_rows(ins), height=300)
    with st.expander("Exact prompt sent to the model"):
        st.code(r.prompt_text, language=None, height=360)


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
    b = st.columns([1, 1, 4])
    can_answer = model_available()
    if can_answer:
        ask = b[0].button("Ask", type="primary", width="stretch",
                          help=f"Build the prompt, then send it to {ANSWER_MODEL}.")  # fmt: skip
        build = b[1].button(
            "Build prompt only",
            width="stretch",
            help="Show what goes into the prompt without calling the model.",
        )
    else:
        ask = False
        build = b[0].button(
            "Build prompt",
            type="primary",
            width="stretch",
            help="Show what goes into the prompt and what is left out.",
        )
        b[1].caption("Model answers are off in this online version; run the app locally "
                     "with Ollama to get them.")  # fmt: skip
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
        e[1].button(
            "Load the sidebar's HotpotQA session", on_click=_load_session, args=(session,),
            disabled=session is None,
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
        pg_compare = st.checkbox(f"Also show the simple baseline ({BASELINE}) side by side",
                                 key="pg_compare")  # fmt: skip

    if ask or build:
        ss.pop("pg_answers", None)
        try:
            tok = playground_tokenizer(tok_name)
            body = playground_body(ss.pg_question, system, edited.to_dict("records"),
                                   pg_budget, pg_policy, pg_order, reserve)  # fmt: skip
            _, scorer = resources()
            out = {"main": run_playground(body, pg_policy, tok, scorer)}
            if pg_compare:
                out["base"] = run_playground(body, BASELINE, tok, scorer)
            ss.pg_out = out
        except AssembleError as exc:
            ss.pg_out = {"error": error_parts(exc)}

    with results_box:
        out = ss.get("pg_out")
        if not out:
            return
        if "error" in out:
            code, message = out["error"]
            st.error(f"**{code}**: {message}")
            return
        results: list[Inspection] = [out["main"]] + ([out["base"]] if "base" in out else [])
        answers: dict[str, object] = ss.setdefault("pg_answers", {})
        if not answers and not ask and can_answer:
            ask = st.button("Ask the model about this prompt",
                            help=f"Needs Ollama and at least {MIN_FREE_GB} GB of free "
                            "memory.")  # fmt: skip
        if ask:
            for ins in results:
                with st.spinner(f"Asking {ANSWER_MODEL} ({ins.method})..."):
                    answers[ins.method] = ask_model(ins.result, answer_llm())
        st.divider()
        cols = st.columns(len(results))
        for col, ins in zip(cols, results, strict=True):
            with col:
                show_method(ins, answers.get(ins.method))
        with st.expander("Tokens per source (chart)"):
            bars = [{"method": i.method, "source": src, "tokens": n}
                    for i in results for src, n in i.per_source.items() if n]  # fmt: skip
            st.altair_chart(stacked_bar(bars, results[0].budget, results[0].method),
                            width="stretch")  # fmt: skip
        st.divider()


playground, inspector = st.tabs(["Ask your documents", "Research inspector"])
with playground:
    playground_tab(session)
with inspector:
    inspector_tab(session)
