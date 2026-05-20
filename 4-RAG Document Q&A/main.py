import streamlit as st
import os
import time
from dotenv import load_dotenv

# LangChain latest imports
from langchain_groq import ChatGroq
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# Load environment variables
load_dotenv()
os.environ["GROQ_API_KEY"] = os.getenv("GROQ_API_KEY")

# Initialize LLM (Groq)
llm = ChatGroq(
    model_name="openai/gpt-oss-120b",
    groq_api_key=os.getenv("GROQ_API_KEY")
)

# Prompt Template
prompt = ChatPromptTemplate.from_template("""
Answer the question based only on the provided context.

<context>
{context}
</context>

Question: {question}
""")

# Create embeddings + vector store
def create_vector_embedding():
    if "vectorstore" not in st.session_state:
        with st.spinner("Processing documents..."):
            loader = PyPDFDirectoryLoader("research_papers")
            docs = loader.load()

            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200
            )

            split_docs = text_splitter.split_documents(docs[:50])

            # HuggingFace Embeddings
            embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2"
            )

            vectorstore = FAISS.from_documents(split_docs, embeddings)

            st.session_state.vectorstore = vectorstore
            st.session_state.docs = split_docs


# UI
st.set_page_config(page_title="RAG Q&A", layout="wide")
st.title("📄 RAG Document Q&A (Groq + HuggingFace)")

user_question = st.text_input("Ask a question from your research papers")

# Button to create embeddings
if st.button("Create Embeddings"):
    create_vector_embedding()
    st.success("✅ Vector Database Ready!")

# Query Flow
if user_question:
    if "vectorstore" not in st.session_state:
        st.warning("⚠️ Please create embeddings first")
        st.stop()

    # ✅ Updated retriever (with top-k)
    retriever = st.session_state.vectorstore.as_retriever(
        search_kwargs={"k": 4}
    )

    # Format retrieved docs
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)

    # LCEL RAG Chain
    rag_chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    # Run query
    start = time.time()
    answer = rag_chain.invoke(user_question)
    end = time.time()

    # Output
    st.subheader("✅ Answer")
    st.write(answer)

    st.caption(f"⏱ Response Time: {round(end - start, 2)} sec")

    # ✅ FIXED: Use .invoke() instead of deprecated method
    with st.expander("📄 Retrieved Context"):
        docs = retriever.invoke(user_question)
        for i, doc in enumerate(docs):
            st.markdown(f"**Document {i+1}:**")
            st.write(doc.page_content)
            st.write("---")