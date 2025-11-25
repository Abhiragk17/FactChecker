from __future__ import annotations

import json
import os
from typing import List

import pandas as pd
import streamlit as st

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
print(f"Adding {BASE_DIR} to sys.path")
sys.path.append(str(BASE_DIR))

from src.fact_checker import ClaimExtractor, FactCheckPipeline, GeminiComparator, WeaviateRetriever
from src.fact_checker.config import PipelineConfig


@st.cache_resource
def load_pipeline() -> FactCheckPipeline:
    return FactCheckPipeline(
        extractor=ClaimExtractor(),
        retriever=WeaviateRetriever(),
        comparator=GeminiComparator(),
    )


st.set_page_config(page_title="LLM Fact Checker", layout="wide")
st.title("LLM-Powered Fact Checker")
st.caption("Claims → Weaviate retrieval → Gemini verdict")

if not os.environ.get("GEMINI_API_KEY"):
    st.warning("Set GEMINI_API_KEY before using the app.", icon="⚠️")

pipeline = load_pipeline()
cfg = PipelineConfig()

text_input = st.text_area("Paste a short news or social post:", height=160)
top_k = st.slider("Evidence count", 1, 6, cfg.top_k)
feedback_toggle = st.toggle("Was this helpful?", value=True)

if st.button("Fact-check", type="primary"):
    if not text_input.strip():
        st.error("Please enter a claim or paragraph.")
    else:
        with st.spinner("Running retrieval + Gemini..."):
            results = pipeline.run(text_input, top_k=top_k)
        if not results:
            st.info("No actionable claims found.")
        else:
            st.success(f"Processed {len(results)} claim(s). Feedback: {'👍' if feedback_toggle else '👎'}")
            st.json(results)
            st.subheader("Tabular View")
            st.dataframe(pd.DataFrame(results))

st.sidebar.header("Debug")
st.sidebar.markdown("Environment")
env_data: List[str] = []
for key in ["GEMINI_MODEL", "FACT_CLASS", "EMBEDDING_MODEL"]:
    env_data.append(f"{key}: {os.environ.get(key, 'default')}")
st.sidebar.code("\n".join(env_data))

st.sidebar.markdown("Export JSON")
if st.sidebar.button("Copy JSON"):
    if text_input.strip():
        res = pipeline.run(text_input, top_k=top_k)
        st.sidebar.text_area("Results", value=json.dumps(res, indent=2), height=200)