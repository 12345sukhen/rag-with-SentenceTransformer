import streamlit as st
import faiss
import numpy as np
from PyPDF2 import PdfReader
from sentence_transformers import SentenceTransformer

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Initialize session state
if "documents" not in st.session_state:
    st.session_state.documents = []
    st.session_state.embeddings = None
    st.session_state.index = None

st.title("📄 PDF Upload + Vector Search")

# Upload PDF
uploaded_file = st.file_uploader("Upload a PDF", type="pdf")
if uploaded_file:
    reader = PdfReader(uploaded_file)
    text = "\n".join(page.extract_text() for page in reader.pages if page.extract_text())
    chunks = text.split("\n")
    st.session_state.documents = chunks

    # Embed and index
    embeddings = model.encode(chunks)
    st.session_state.embeddings = embeddings
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(embeddings))
    st.session_state.index = index
    st.success("PDF processed and indexed!")

# Search
query = st.text_input("Enter your search query:")
if query and st.session_state.index:
    query_embedding = model.encode([query])
    D, I = st.session_state.index.search(np.array(query_embedding), k=5)

    st.subheader("🔍 Top Matches:")
    for i, idx in enumerate(I[0]):
        st.write(f"{i+1}. {st.session_state.documents[idx]} (Score: {D[0][i]:.4f})")
