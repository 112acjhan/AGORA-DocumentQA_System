import streamlit as st
from src.retriever import Retriever
from src.answer import generate_answer


st.set_page_config(page_title="AGORA RAG Chatbot")

st.title("AI GOvernance and Regulatory Archive(AGORA) Document QA")
st.write("Ask questions over the AI governance document corpus.")


@st.cache_resource
def load_retriever():
    return Retriever()


retriever = load_retriever()

question = st.text_input("Ask a question:")

top_k = st.slider("Number of results", min_value=1, max_value=10, value=5)

diverse_by_document = st.toggle(
    "Diverse documents",
    value=True,
    help="When enabled, only the best segment per document is used."
)

if st.button("Ask") and question:
    with st.spinner("Retrieving relevant segments..."):
        segment_results = retriever.retrieve(
            question,
            top_k=top_k,
            diverse_by_document=diverse_by_document
        )

    with st.spinner("Generating answer..."):
        answer = generate_answer(question, segment_results)

    st.subheader("Answer")
    st.write(answer)

    st.subheader("Retrieved Sources")

    for result in segment_results:
        with st.expander(
            f"{result['official_name']} | Segment {result['segment_id']} | Score {result['similarity_score']:.3f}"
        ):
            st.write(f"**Authority:** {result['authority']}")
            st.write(f"**Activity Date:** {result['activity_date']}")
            st.write(f"**Source:** {result['source_link']}")
            st.write(result["text"])