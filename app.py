import os

import streamlit as st

from rag_utility import answer_question, process_document_to_chroma_db

working_dir = os.path.dirname(os.path.abspath(__file__))

st.set_page_config(page_title="Document Q&A", page_icon=":page_facing_up:", layout="centered")
st.title("Document Q&A")
st.caption("Upload a PDF, then ask questions answered from that document.")

if "processed_name" not in st.session_state:
    st.session_state.processed_name = None

uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"])

if uploaded_file is not None:
    file_key = f"{uploaded_file.name}:{uploaded_file.size}"
    if st.session_state.processed_name != file_key:
        save_path = os.path.join(working_dir, uploaded_file.name)
        with open(save_path, "wb") as saved:
            saved.write(uploaded_file.getbuffer())
        with st.spinner("Reading and indexing the document..."):
            try:
                chunks = process_document_to_chroma_db(save_path)
            except Exception as exc:
                st.error(f"Could not process the PDF: {exc}")
            else:
                st.session_state.processed_name = file_key
                st.session_state.display_name = uploaded_file.name
                st.success(f"Document processed ({chunks} text chunks).")

if st.session_state.get("display_name"):
    st.info(f"Current document: {st.session_state.display_name}")

user_question = st.text_area("Ask a question about the document")

if st.button("Answer"):
    if not st.session_state.processed_name:
        st.warning("Upload a PDF first.")
    elif not user_question.strip():
        st.warning("Enter a question.")
    else:
        with st.spinner("Searching the document..."):
            try:
                answer = answer_question(user_question)
            except Exception as exc:
                st.error(str(exc))
            else:
                st.markdown("### Answer")
                st.markdown(answer)
