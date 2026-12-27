"""Demo interface: streamlit run ui.py"""
import json

import pandas as pd
import streamlit as st

from app.agent import ask, cost_usd
from app.config import FIRST_DAY, HOST, LAST_DAY, MODELS, RESULTS

EXAMPLES = ["Was there any suspicious activity yesterday? If so, which account was affected, and which MITRE ATT&CK "
            "technique does it correspond to?",
            "How many failed login attempts were there yesterday?",
            "Which IP address has the most failed login attempts?",
            "What is password spraying, and what is its MITRE ATT&CK ID?",
            "Which password did the attacker use to log in to the deploy account?"]

st.set_page_config(page_title="Log Analysis Assistant", page_icon=":material/search:", layout="wide")
st.title("Log Analysis Assistant")
st.caption(f"Server {HOST}, authentication log from {FIRST_DAY} to {LAST_DAY}. "
           "The assistant's clock is fixed at 2026-12-21, so \"yesterday\" is 2026-12-20.")


def show(run):
    answer, _, final = run["trace"]["answer"].partition("FINAL:")
    st.markdown(answer.strip().replace("$", "\\$") or "_No explanation was given._")
    if final.strip():
        st.info(f"**Short answer:** {final.strip()}")
    t = run["trace"]
    a, b, c, d = st.columns(4)
    a.metric("Response time", f"{t['latency']:.1f} s")
    b.metric("Model calls", len(t["llm_calls"]))
    c.metric("Tokens", f"{sum(x['input_tokens'] + x['output_tokens'] for x in t['llm_calls']):,}")
    d.metric("Estimated cost", f"${cost_usd(t, run['model']):.5f}")
    for i, step in enumerate(t["steps"], 1):
        with st.expander(f"Step {i}: {step['tool']}" + ("" if step["ok"] else " (error)")):
            st.code(json.dumps(step["args"], ensure_ascii=False), language="json")
            try:
                st.json(json.loads(step["result"]))
            except json.JSONDecodeError:
                st.text(step["result"])
    if run["mode"] == "baseline":
        with st.expander("Retrieved excerpts"):
            st.text(t["context"])


ask_tab, results_tab = st.tabs(["Ask", "Evaluation results"])
with ask_tab:
    left, right = st.columns(2)
    model = left.selectbox("Model", list(MODELS), format_func=lambda k: f"{k} ({MODELS[k]['model']})")
    mode = right.radio("System", ["tools", "baseline"], horizontal=True,
                       format_func={"tools": "Tools + RAG", "baseline": "Baseline (plain RAG)"}.get)
    example = st.selectbox("Example questions", EXAMPLES, index=None, placeholder="Choose an example, or type below")
    with st.form("question_form"):
        question = st.text_input("Your question", value=example or "")
        sent = st.form_submit_button("Ask", type="primary")
    if sent and question.strip():
        with st.spinner("Working on it. Local models can take a minute or more."):
            try:
                st.session_state.run = dict(question=question, mode=mode, model=model,
                                            trace=ask(question, mode, model))
            except Exception as e:
                st.session_state.pop("run", None)
                st.error(f"The model could not be reached or returned an error: {str(e)[:300]}")
    if "run" in st.session_state:
        st.subheader(st.session_state.run["question"])
        show(st.session_state.run)

with results_tab:
    if (RESULTS / "summary.csv").exists():
        for name in ("accuracy", "accuracy_by_type", "latency"):
            st.image(str(RESULTS / f"{name}.png"), width=850)
        st.dataframe(pd.read_csv(RESULTS / "summary.csv", index_col=0).T.round(3), height=700)
    else:
        st.write("No results yet. Run the evaluation, then `python -m evaluation.report`.")
