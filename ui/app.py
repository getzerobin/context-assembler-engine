"""Streamlit inspector: pick a session, change the budget and policy, and see what was
included, what was dropped and why.

    make ui            # streamlit run ui/app.py

Environment: ``ASSEMBLER_SCORER=bm25`` uses the offline BM25 scorer (no model download);
the default is the shipped hybrid BM25 + MiniLM scorer, the one the evaluation used.
The inspector never calls an LLM. Gold labels are eval-only ground truth, shown so you can
see whether the evidence survived; the assembler never reads them.
"""

from __future__ import annotations

import html
import os
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:  # `streamlit run ui/app.py` puts ui/ on the path, not the root
    sys.path.insert(0, str(ROOT))

from assembler.config import get_settings  # noqa: E402
from assembler.order import ORDERINGS  # noqa: E402
from assembler.scoring import BM25Scorer, ScoringParams, UtilityScorer  # noqa: E402
from assembler.tokenizer import Tokenizer, default_tokenizer  # noqa: E402
from eval.make_sessions import DATA_DIR, Session, load_sessions, load_splits  # noqa: E402
from ui.inspect_core import (  # noqa: E402
    BUDGET_PRESETS,
    METHODS,
    OVERHEAD,
    REASON_HELP,
    SOURCE_ORDER,
    Inspection,
    budget_plan_rows,
    filter_sessions,
    inspect_session,
    plan_summary,
    session_label,
)

# Categorical slots 1-6 of the validated reference palette, in fixed order (light, dark);
# the template overhead is a neutral grey. Colour follows the source in every chart.
LIGHT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#9c9c9c"]
DARK = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#6b6b6b"]
SOURCES = [*SOURCE_ORDER, OVERHEAD]

st.set_page_config(page_title="Context Assembler inspector", layout="wide")


@st.cache_resource(show_spinner="Loading tokenizer and scorer...")
def resources() -> tuple[Tokenizer, UtilityScorer]:
    tok = default_tokenizer()
    if os.environ.get("ASSEMBLER_SCORER", "default") == "bm25":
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
        y=alt.Y("method:N", sort=list(dict.fromkeys(df["method"])), title=None),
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
if not full_data:
    st.info(
        "Showing the 5 test-fixture sessions: `data/sessions.jsonl` is not built. "
        "Run `make data sessions` (downloads HotpotQA, no LLM) for all 600."
    )
with st.sidebar:
    st.header("Request")
    split = st.radio(
        "Split", ["test", "dev", "all"] if full_data else ["all", "test", "dev"], horizontal=True
    )
    kind = st.selectbox("Slice", ["all", "bridge", "comparison", "follow_up"])
    pool = filter_sessions(sessions, split_of, split, kind)
    if not pool:
        st.warning("No session matches this filter.")
        st.stop()
    session = st.selectbox(
        f"Session ({len(pool)})",
        pool,
        format_func=lambda s: session_label(s, split_of.get(s.gold.hotpot_id, "?")),
    )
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
        "(ordering does not apply to them). The inspector never calls an LLM."
    )

# main: what happened
try:
    ins = run(session, budget, method, ordering)
except Exception as exc:  # e.g. pinned items larger than a tiny custom budget
    st.error(f"Assembly failed: {exc}")
    st.stop()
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
            f"- Pinned: **{plan['pinned_tokens']}**, safety margin **{plan['safety_margin']}**, "
            f"left for scored items **{plan['available_for_scored']}**\n"
            + (f"- Classified need: **{need.get('need')}** (cues: "
               f"{', '.join(need.get('cues', [])) or 'none'})\n" if need else "")
            + (f"- Relevance floor: {exp['relevance_floor']}\n" if "relevance_floor" in exp else "")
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
        st.dataframe(df, hide_index=True, width="stretch", height=360)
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
