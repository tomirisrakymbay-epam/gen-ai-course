"""Streamlit UI: `streamlit run app_streamlit.py`"""
import streamlit as st

from rag.factory import build_pipeline

st.set_page_config(page_title="Kazakhstan Travel Assistant", page_icon="🏔️")
st.title("🏔️ Kazakhstan Travel Assistant")
st.caption("Ask about destinations, food, transport and itineraries; follow-up questions keep their context. "
           "Answers are grounded in curated travel guides (RAG over Qdrant).")


@st.cache_resource
def get_rag(mode: str):
    return build_pipeline(mode)


mode = st.sidebar.radio("Retrieval pipeline", ["advanced", "baseline"],
                        captions=["Module 4: query rewriting, destination-aware hybrid retrieval, re-ranking, relevance gate",
                                  "Module 3: dense top-k on the raw question"])
top_k = st.sidebar.slider("Documents to retrieve (top-k)", 1, 8, 4)
if st.sidebar.button("New conversation") or st.session_state.get("mode") != mode:
    st.session_state.update(mode=mode, history=[], state=None)
rag = get_rag(mode)
if st.session_state.get("state") is None and hasattr(rag, "new_state"):
    st.session_state.state = rag.new_state()

for role, text in st.session_state.history:
    st.chat_message(role).write(text)

if question := st.chat_input("e.g. Tell me about Charyn Canyon - then: how do I get there?"):
    st.chat_message("user").write(question)
    with st.spinner("Searching guides..."):
        result = rag.ask(question, top_k=top_k, state=st.session_state.state, history=st.session_state.history)
    st.chat_message("assistant").write(result.answer)
    with st.expander("Retrieved context"):
        d = result.debug or {}
        if result.standalone_question and result.standalone_question != question:
            st.markdown(f"**Standalone question:** {result.standalone_question}")
        if d.get("targets"):
            st.markdown(f"**Destinations:** {', '.join(d['targets'])}")
        if d.get("gated"):
            st.markdown(f"**Relevance gate:** best re-ranker score `{d['best_score']:.2f}` below threshold, so no context")
        for h in result.hits:
            st.markdown(f"**{h.payload['title']}** / {h.payload['section']} - score `{h.score:.3f}`")
            st.text(h.payload["text"])
    st.session_state.history += [("user", question), ("assistant", result.answer)]
