"""Web app for the LLM sampling benchmark.  Run:  streamlit run app.py"""
import os
from pathlib import Path
import altair as alt
import pandas as pd
import streamlit as st

import benchmark as bm

RESULTS = Path(__file__).parent / "results"
METRICS = {
    "determinism": "Determinism (higher = more repeatable)",
    "hallucination": "Hallucination rate (lower = better)",
    "structure": "Valid JSON rate (higher = better)",
}

st.set_page_config(page_title="LLM Sampling Benchmark", layout="wide")
st.title("LLM Sampling Benchmark")
st.caption("How Temperature, Top-K and Top-P change the answers of small local models.")


@st.cache_data
def load(name):
    path = RESULTS / name
    return pd.read_csv(path) if path.exists() else None


def results_tab():
    summary = load("summary_results.csv")
    if summary is None:
        st.info("No results yet. Run `python benchmark.py`, then reload this page.")
        return
    param = st.radio("Parameter", list(bm.SWEEPS), horizontal=True)
    data = summary[summary["parameter"] == param]
    for col, (metric, label) in zip(st.columns(3), METRICS.items()):
        col.subheader(metric.title())
        col.caption(label)
        chart = alt.Chart(data).mark_line(point=True).encode(
            x=alt.X("value:Q", title=param),
            y=alt.Y(f"{metric}:Q", title=None, scale=alt.Scale(domain=[0, 1.05])),
            color=alt.Color("model:N", legend=alt.Legend(orient="bottom", direction="vertical", title=None)),
            tooltip=["model", "value", metric],
        )
        col.altair_chart(chart, width="stretch")
    st.dataframe(data, hide_index=True)
    report = RESULTS / "report.pdf"
    if report.exists():
        st.download_button("Download PDF report", report.read_bytes(), "report.pdf")

def answers_tab():
    raw = load("raw_outputs.csv")
    if raw is None:
        st.info("No saved answers yet. Run `python benchmark.py` first.")
        return
    for col, name in zip(st.columns(4), ["model", "parameter", "value", "prompt_id"]):
        raw = raw[raw[name] == col.selectbox(name, sorted(raw[name].unique()))]
    if raw.empty:
        st.info("No answers for this combination.")
        return
    st.markdown(f"**Prompt:** {raw['prompt'].iloc[0]}")
    for _, row in raw.iterrows():
        with st.expander(f"Run {row['run'] + 1}", expanded=True):
            st.text(row["response"])


def live_tab():
    if os.environ.get("VERCEL"):
        st.info("Live generation needs Ollama, so it works only when you run this app on your own computer.")
        return
    if bm.ollama is None:
        st.warning("Install the `ollama` package to use this tab.")
        return
    model = st.selectbox("Model", list(bm.MODELS))
    params = {}
    c1, c2, c3 = st.columns(3)
    params["temperature"] = c1.slider("Temperature", 0.0, 2.0, bm.BASELINE["temperature"], 0.1)
    params["top_k"] = c2.slider("Top-K", 1, 100, bm.BASELINE["top_k"])
    params["top_p"] = c3.slider("Top-P", 0.05, 1.0, bm.BASELINE["top_p"], 0.05)
    runs = st.slider("Number of runs", 1, 5, bm.N_RUNS)

    presets = {p["id"]: p for p in bm.PROMPTS}
    choice = st.selectbox("Prompt", ["Custom"] + list(presets))
    meta = presets.get(choice)
    if meta:
        prompt = meta["prompt"]
        st.info(prompt)
    else:
        prompt = st.text_area("Your prompt")

    if not st.button("Generate answers", type="primary", disabled=not prompt.strip()):
        return
    try:
        with st.spinner("Generating. The first run can take a while."):
            bm.ensure_server()
            answers = [bm.generate(bm.MODELS[model], prompt, params) for _ in range(runs)]
    except Exception as e:
        st.error(f"Could not get an answer from Ollama: {e}\n\n"
                 f"Check that Ollama is installed and run `ollama pull {bm.MODELS[model]}`.")
        return

    if runs > 1:
        st.metric("Determinism", f"{bm.mean_pairwise_similarity(answers):.2f}")
    for i, text in enumerate(answers, 1):
        st.markdown(f"**Run {i}**")
        st.text(text)
        if meta:
            halluc, structure = bm.score_row({"response": text}, meta)
            if pd.notna(halluc):
                st.caption("Flagged as hallucination" if halluc else "Passed the hallucination check")
            if pd.notna(structure):
                st.caption("Valid JSON with required keys" if structure else "Invalid JSON or missing keys")


for tab, render in zip(st.tabs(["Results", "Saved answers", "Try it live"]),
                       [results_tab, answers_tab, live_tab]):
    with tab:
        render()