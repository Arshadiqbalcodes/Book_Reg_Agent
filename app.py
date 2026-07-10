import os
import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq

# Load environment variables
load_dotenv()

# Get API Keys
GROQ_API_KEY = st.secrets["GROQ_API_KEY"]
PINECONE_API_KEY = st.secrets["PINECONE_API_KEY"]
PINECONE_INDEX_NAME = st.secrets["PINECONE_INDEX_NAME"]

# Streamlit UI
st.set_page_config(
    page_title="📚 Book RAG Agent",
    page_icon="Book Agentic Reg",
    layout="wide"
)

st.title("📚 Book RAG Agent \n    CS403 DATA BASE  ")

# Check API Keys
if not GROQ_API_KEY:
    st.error("❌ GROQ_API_KEY not found in .env")
    st.stop()

if not PINECONE_API_KEY:
    st.error("❌ PINECONE_API_KEY not found in .env")
    st.stop()

if not PINECONE_INDEX_NAME:
    st.error("❌ PINECONE_INDEX_NAME not found in .env")
    st.stop()

# Initialize Groq LLM
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=GROQ_API_KEY,
    temperature=0
)

# Load PDF
pdf_path = "data/CS403 Handouts.pdf"

loader = PyPDFLoader(pdf_path)
documents = loader.load()

st.success(f"Loaded {len(documents)} pages.")

# Split into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = text_splitter.split_documents(documents)

st.success(f"Created {len(chunks)} chunks.")

# # Load Embedding Model
# embeddings = HuggingFaceEmbeddings(
#     model_name="sentence-transformers/all-MiniLM-L6-v2"
# )

# st.success("Embedding model loaded successfully!")

# # Test embedding
# sample_vector = embeddings.embed_query(chunks[0].page_content)

# st.success(f"Embedding dimension: {len(sample_vector)}")

# Display first chunk
st.subheader("First Chunk Preview")
st.write(chunks[0].page_content[:1000])

# Ask a question
question = st.text_input("Ask a question about the book")

if question:
    context = "\n\n".join(
        [chunk.page_content for chunk in chunks[:5]]
    )

    prompt = f"""
Use the following context to answer the question.

Context:
{context}

Question:
{question}
"""

    response = llm.invoke(prompt)

    st.subheader("Answer")
    st.write(response.content)