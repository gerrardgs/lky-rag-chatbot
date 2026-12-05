"""Web chat UI. Run: streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lky.factory import make_agent  # noqa: E402

st.set_page_config(page_title="What Would Lee Kuan Yew Do?", page_icon="💬")
st.title("What Would Lee Kuan Yew Do?")
st.caption("AI simulation grounded in Lee Kuan Yew's public speeches (1950-1996, National Archives of Singapore). "
           "It is not Lee Kuan Yew. Words in quotation marks are checked word for word against the cited speech; "
           "everything else is paraphrase or clearly marked reasoning.")


@st.cache_resource
def agent():
    return make_agent()


if "history" not in st.session_state:
    st.session_state.history = []

for turn in st.session_state.history:
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])
        for s in turn.get("sources", []):
            st.markdown(f"- **{s['ref']}** [{s['title']} ({s['year']})]({s['url']})")

question = st.chat_input("Ask about life, geopolitics, history, leadership...")
if question:
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching the speeches..."):
            result = agent().ask(question).to_dict()
        st.markdown(result["answer"])
        for s in result["sources"]:
            st.markdown(f"- **{s['ref']}** [{s['title']} ({s['year']})]({s['url']})")
        with st.expander("How this answer was checked"):
            st.json({"route": result["category"], "checks": result["checks"], "trace": result["trace"]})
    st.session_state.history.append({"role": "assistant", "content": result["answer"], "sources": result["sources"]})
