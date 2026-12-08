# RAG Document Q&A

Upload a PDF and ask questions. The app splits the document into chunks, stores embeddings in a local Chroma database, and answers from those chunks.

## Setup

```bash
pip install -r requirements.txt
```

Create a `.env` file in this folder:

```env
GROQ_API_KEY=your_api_key_here
```

## Run

```bash
streamlit run app.py
```

Upload a PDF, wait until it is indexed, then ask a question about that document.
