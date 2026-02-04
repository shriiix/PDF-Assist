import streamlit as st
import os
from dotenv import load_dotenv
from src.utils.config import load_config
from src.loaders.pdf_loader import PDFLoader
from src.processing.text_splitter import TextSplitter
from src.embeddings.embedder import Embedder
from src.vectorstore.faiss_db import FAISSVectorStore
from src.chains.qa_chain import QACHAIN

load_dotenv()
config = load_config()

@st.cache_resource
def process_pdf(pdf_file):
    """Process PDF into vector store"""
    loader = PDFLoader()
    text = loader.load(pdf_file)
    
    splitter = TextSplitter()
    chunks = splitter.split(text)
    
    embedder = Embedder()
    embeddings = embedder.get_embeddings()
    
    vectorstore = FAISSVectorStore()
    vectorstore.build_from_docs(chunks, embeddings)
    return vectorstore

def main():
    st.set_page_config(page_title="PDF Q&A Bot", page_icon="🤖")
    st.title("📄 AI-Powered PDF Chatbot")

    # Config sidebar
    api_key = st.sidebar.text_input("OpenAI API Key", type="password")
    if not api_key:
        st.info("👈 Enter OpenAI API Key in sidebar")
        st.stop()
    os.environ["GROQ_API_KEY"] = api_key

    # File upload
    pdf_file = st.file_uploader("Upload PDF", type="pdf")
    
    if pdf_file:
        with st.spinner("🔄 Processing PDF..."):
            vectorstore = process_pdf(pdf_file)
            st.success("✅ PDF processed!")
        
        # Chat interface
        question = st.text_input("💬 Ask a question:")
        if question:
            with st.spinner("🤔 Thinking..."):
                qa = QACHAIN(vectorstore)
                answer = qa.run(question)
            
            st.subheader("📝 Answer:")
            st.write(answer['result'])
            
            with st.expander("📚 Sources"):
                for i, source in enumerate(answer['source_documents'], 1):
                    st.write(f"**Source {i}:** {source.page_content[:300]}...")

if __name__ == "__main__":
    main()
