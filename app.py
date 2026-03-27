import os
import shutil
import tempfile
from typing import List, Tuple

import streamlit as st
from langchain_chroma import Chroma
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_community.document_loaders import PyPDFLoader
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

# -----------------------------
# Page config
# -----------------------------
st.set_page_config(
    page_title="AI PDF Chat Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# -----------------------------
# Custom CSS
# -----------------------------
st.markdown(
    """
    <style>
        .stApp {
            background: linear-gradient(180deg, #0b1020 0%, #111827 100%);
            color: #f9fafb;
        }

        .main-title {
            font-size: 2.7rem;
            font-weight: 800;
            color: #ffffff;
            margin-bottom: 0.2rem;
        }

        .subtitle {
            color: #cbd5e1;
            font-size: 1rem;
            margin-bottom: 1.5rem;
        }

        .hero-box {
            background: linear-gradient(135deg, rgba(59,130,246,0.15), rgba(168,85,247,0.15));
            border: 1px solid rgba(255,255,255,0.08);
            padding: 1.2rem 1.2rem 1rem 1.2rem;
            border-radius: 18px;
            margin-bottom: 1rem;
        }

        .metric-card {
            background: rgba(255,255,255,0.04);
            border: 1px solid rgba(255,255,255,0.08);
            padding: 0.9rem 1rem;
            border-radius: 16px;
            text-align: center;
        }

        .metric-title {
            font-size: 0.9rem;
            color: #cbd5e1;
        }

        .metric-value {
            font-size: 1.4rem;
            font-weight: 700;
            color: #ffffff;
        }

        .source-box {
            background: rgba(255,255,255,0.04);
            border-left: 4px solid #60a5fa;
            padding: 0.8rem 1rem;
            border-radius: 12px;
            margin-top: 0.8rem;
            margin-bottom: 0.5rem;
        }

        section[data-testid="stSidebar"] {
            background: rgba(255,255,255,0.04);
            border-right: 1px solid rgba(255,255,255,0.06);
        }

        .uploaded-file {
            background: rgba(255,255,255,0.04);
            padding: 0.5rem 0.7rem;
            border-radius: 10px;
            margin-bottom: 0.4rem;
            border: 1px solid rgba(255,255,255,0.05);
        }

        .small-note {
            color: #94a3b8;
            font-size: 0.85rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# -----------------------------
# Config
# -----------------------------
CHROMA_DIR = "chroma_db"
EMBED_MODEL = "mxbai-embed-large:latest"
CHAT_MODEL = "qwen2.5:1.5b"

# -----------------------------
# Session state
# -----------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

if "db_ready" not in st.session_state:
    st.session_state.db_ready = False

if "processed_files" not in st.session_state:
    st.session_state.processed_files = []

if "doc_count" not in st.session_state:
    st.session_state.doc_count = 0

if "chunk_count" not in st.session_state:
    st.session_state.chunk_count = 0

if "chat_history" not in st.session_state:
    st.session_state.chat_history = ChatMessageHistory()

if "sample_question" not in st.session_state:
    st.session_state.sample_question = None

# -----------------------------
# Helper functions
# -----------------------------
def clear_vector_db() -> None:
    if os.path.exists(CHROMA_DIR):
        shutil.rmtree(CHROMA_DIR)


def save_uploaded_files(uploaded_files) -> List[Tuple[str, str]]:
    saved_files = []
    for uploaded_file in uploaded_files:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(uploaded_file.read())
            saved_files.append((tmp_file.name, uploaded_file.name))
    return saved_files


def load_documents(saved_files: List[Tuple[str, str]]):
    documents = []

    for pdf_path, original_name in saved_files:
        loader = PyPDFLoader(pdf_path)
        docs = loader.load()

        for doc in docs:
            doc.metadata["source_file"] = original_name

        documents.extend(docs)

    return documents


def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    return splitter.split_documents(documents)


def build_vector_store(chunks):
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_DIR,
    )
    return vector_store


def load_vector_store():
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    return Chroma(
        persist_directory=CHROMA_DIR,
        embedding_function=embeddings,
    )


def get_llm():
    return ChatOllama(model=CHAT_MODEL, temperature=0)


def format_sources(docs) -> str:
    seen = set()
    lines = []

    for doc in docs:
        file_name = doc.metadata.get("source_file", "Unknown file")
        page = doc.metadata.get("page", "N/A")
        key = (file_name, page)

        if key not in seen:
            seen.add(key)
            lines.append(f"- **{file_name}** — Page {page}")

    return "\n".join(lines) if lines else "- No sources found"


def answer_question(question: str, vector_store):
    retriever = vector_store.as_retriever(search_kwargs={"k": 4})
    docs = retriever.invoke(question)

    context = "\n\n".join(doc.page_content for doc in docs)

    history_messages = st.session_state.chat_history.messages
    history_text = "\n".join([msg.content for msg in history_messages])

    prompt = f"""
You are an AI assistant that answers questions ONLY using the uploaded PDF context.

Rules:
1. Answer only from the provided context.
2. Use conversation history only to understand follow-up questions.
3. If the answer is not present, say: "I couldn't find that in the uploaded documents."
4. Keep the answer clear, structured, and easy to understand.
5. If useful, summarize in bullet points.

Conversation History:
{history_text}

Context:
{context}

Question:
{question}
"""

    llm = get_llm()
    response = llm.invoke(prompt)

    st.session_state.chat_history.add_user_message(question)
    st.session_state.chat_history.add_ai_message(response.content)

    return response.content, docs


def reset_chat():
    st.session_state.messages = []
    st.session_state.chat_history = ChatMessageHistory()


def reset_all():
    clear_vector_db()
    st.session_state.messages = []
    st.session_state.db_ready = False
    st.session_state.processed_files = []
    st.session_state.doc_count = 0
    st.session_state.chunk_count = 0
    st.session_state.chat_history = ChatMessageHistory()


# -----------------------------
# Sidebar
# -----------------------------
with st.sidebar:
    st.markdown("## ⚙️ Control Panel")

    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help="Upload one or more PDF documents to chat with them.",
    )

    if uploaded_files:
        st.markdown("### 📂 Uploaded Files")
        for file in uploaded_files:
            st.markdown(
                f"<div class='uploaded-file'>📄 {file.name}</div>",
                unsafe_allow_html=True,
            )

    col1, col2 = st.columns(2)

    with col1:
        process_clicked = st.button("Process", use_container_width=True)

    with col2:
        clear_clicked = st.button("Clear Chat", use_container_width=True)

    if process_clicked:
        if not uploaded_files:
            st.warning("Please upload at least one PDF.")
        else:
            try:
                with st.spinner("Reading PDFs and building vector database..."):
                    clear_vector_db()
                    saved_files = save_uploaded_files(uploaded_files)
                    documents = load_documents(saved_files)
                    chunks = split_documents(documents)
                    build_vector_store(chunks)

                    for path, _ in saved_files:
                        if os.path.exists(path):
                            os.remove(path)

                    st.session_state.db_ready = True
                    st.session_state.processed_files = [file.name for file in uploaded_files]
                    st.session_state.doc_count = len(documents)
                    st.session_state.chunk_count = len(chunks)
                    st.session_state.chat_history = ChatMessageHistory()

                st.success("Documents processed successfully.")
            except Exception as e:
                st.error(f"Processing failed: {e}")

    if clear_clicked:
        reset_chat()
        st.rerun()

    st.markdown("---")

    if st.button("Reset Everything", use_container_width=True):
        reset_all()
        st.rerun()

    st.markdown("### 💡 Sample Questions")
    sample_questions = [
        "What is this document about?",
        "Summarize the main points.",
        "What are the important recommendations?",
        "List the key steps mentioned in the PDF.",
    ]

    for item in sample_questions:
        if st.button(item, use_container_width=True):
            st.session_state.sample_question = item

    st.markdown("---")
    st.markdown(
        "<div class='small-note'>Built with Streamlit, LangChain, Ollama, and Chroma.</div>",
        unsafe_allow_html=True,
    )

# -----------------------------
# Main header
# -----------------------------
st.markdown(
    """
    <div class="hero-box">
        <div class="main-title">🤖 AI PDF Chat Assistant</div>
        <div class="subtitle">
            Upload documents, process them with RAG, and ask natural language questions with source-based answers.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

metric_col1, metric_col2, metric_col3 = st.columns(3)

with metric_col1:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-title">Processed Files</div>
            <div class="metric-value">{len(st.session_state.processed_files)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with metric_col2:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-title">Pages Loaded</div>
            <div class="metric-value">{st.session_state.doc_count}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with metric_col3:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-title">Text Chunks</div>
            <div class="metric-value">{st.session_state.chunk_count}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

if not st.session_state.db_ready:
    st.info("📂 Upload and process PDFs to start chatting with your documents.")

if st.session_state.processed_files:
    st.markdown("### 📚 Active Documents")
    st.write(", ".join(st.session_state.processed_files))

# -----------------------------
# Chat history
# -----------------------------
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

        if message["role"] == "assistant" and message.get("sources"):
            st.markdown(
                f"<div class='source-box'><b>Sources</b><br>{message['sources'].replace(chr(10), '<br>')}</div>",
                unsafe_allow_html=True,
            )

# -----------------------------
# Chat input
# -----------------------------
question = st.chat_input("Ask a question about your PDF documents...")

if st.session_state.sample_question:
    question = st.session_state.sample_question
    st.session_state.sample_question = None

if question:
    st.session_state.messages.append({"role": "user", "content": question})

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if not os.path.exists(CHROMA_DIR):
            response = "Please upload and process PDF documents first."
            sources_text = ""
            st.warning(response)
        else:
            try:
                with st.spinner("🤖 AI is analyzing your documents..."):
                    vector_store = load_vector_store()
                    response, docs = answer_question(question, vector_store)
                    sources_text = format_sources(docs)

                st.markdown(response)
                st.markdown(
                    f"<div class='source-box'><b>Sources</b><br>{sources_text.replace(chr(10), '<br>')}</div>",
                    unsafe_allow_html=True,
                )
            except Exception as e:
                response = f"Something went wrong: {e}"
                sources_text = ""
                st.error(response)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": response,
            "sources": sources_text,
        }
    )

st.markdown(
    """
    <hr style="margin-top:30px;">
    <p style="text-align:center; color:#94a3b8;">
    Built by Thakshi • AI PDF Chat Assistant • 2026
    </p>
    """,
    unsafe_allow_html=True,
)