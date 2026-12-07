import os

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import UnstructuredPDFLoader
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

try:
    from langchain.chains import RetrievalQA
except ImportError:
    from langchain_classic.chains import RetrievalQA

load_dotenv()

working_dir = os.path.dirname(os.path.abspath(__file__))
vectorstore_dir = os.path.join(working_dir, "doc_vectorstore")

_embedding = None
_llm = None


def get_embedding():
    global _embedding
    if _embedding is None:
        _embedding = HuggingFaceEmbeddings()
    return _embedding


def get_llm():
    global _llm
    if _llm is None:
        _llm = ChatGroq(
            model="openai/gpt-oss-20b",
            temperature=0,
            max_tokens=800,
        )
    return _llm


def process_document_to_chroma_db(file_path):
    """Load a PDF, split it, and store the chunks in a local Chroma database."""
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"PDF not found: {file_path}")

    loader = UnstructuredPDFLoader(file_path)
    documents = loader.load()
    if not documents:
        raise ValueError("No text could be read from this PDF.")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=2000,
        chunk_overlap=200,
    )
    texts = text_splitter.split_documents(documents)
    if not texts:
        raise ValueError("The PDF did not produce any text chunks.")

    Chroma.from_documents(
        documents=texts,
        embedding=get_embedding(),
        persist_directory=vectorstore_dir,
    )
    return len(texts)


def answer_question(user_question):
    """Answer a question from the indexed document."""
    question = (user_question or "").strip()
    if not question:
        raise ValueError("Please enter a question.")
    if not os.getenv("GROQ_API_KEY"):
        raise ValueError("GROQ_API_KEY is missing. Add it to the .env file in this folder.")
    if not os.path.isdir(vectorstore_dir):
        raise ValueError("Upload and process a PDF before asking a question.")

    vectordb = Chroma(
        persist_directory=vectorstore_dir,
        embedding_function=get_embedding(),
    )
    qa_chain = RetrievalQA.from_chain_type(
        llm=get_llm(),
        chain_type="stuff",
        retriever=vectordb.as_retriever(),
    )
    response = qa_chain.invoke({"query": question})
    return response["result"]
