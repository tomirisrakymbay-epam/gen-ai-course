"""Streamlit UI: `streamlit run app_streamlit.py`"""
import streamlit as st

from app_cli import build_pipeline

st.set_page_config(page_title="Kazakhstan Travel Assistant", page_icon="🏔️")
st.title("🏔️ Kazakhstan Travel Assistant")
st.caption("Ask about destinations, food, transport and itineraries. Answers are grounded in curated travel guides (RAG over Qdrant).")


@st.cache_resource
def get_rag():
    return build_pipeline()


top_k = st.sidebar.slider("Documents to retrieve (top-k)", 1, 8, 4)
if "history" not in st.session_state:
    st.session_state.history = []

for role, text in st.session_state.history:
    st.chat_message(role).write(text)

if question := st.chat_input("e.g. 3 days in Almaty in October, what should I see?"):
    st.chat_message("user").write(question)
    with st.spinner("Searching guides..."):
        result = get_rag().ask(question, top_k=top_k)
    st.chat_message("assistant").write(result.answer)
    with st.expander("Retrieved context"):
        for h in result.hits:
            st.markdown(f"**{h.payload['title']}** / {h.payload['section']} - score `{h.score:.3f}`")
            st.text(h.payload["text"])
    st.session_state.history += [("user", question), ("assistant", result.answer)]
