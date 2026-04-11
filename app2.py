import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

from transformers import pipeline

# Load local LLM (free)
@st.cache_resource
def load_llm():
    return pipeline(
        "text-generation",
        model="distilgpt2",   # lightweight, always compatible
        max_new_tokens=200
    )
llm_pipeline = load_llm()

# Load PDF
uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

if uploaded_file:
    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.read())

    loader = PyPDFLoader("temp.pdf")
    documents = loader.load()

    # Split text
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    docs = text_splitter.split_documents(documents)

    # FREE embeddings (local)
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    db = FAISS.from_documents(docs, embeddings)

    # Ask question
    query = st.text_input("Ask a question")

    if query:
        results = db.similarity_search(query)

        # Extract text
        context = "\n".join([doc.page_content for doc in results])

        # Generate answer locally
        # prompt = f"Answer the question based on the context below:\n\n{context}\n\nQuestion: {query}"
        prompt = f"""Context:{context}Question: {query}Answer:"""
        response = llm_pipeline(prompt)
        answer = response[0]["generated_text"]
        st.write(answer)
