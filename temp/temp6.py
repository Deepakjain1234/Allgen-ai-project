import os

# =====================================================
# IMPORTS
# =====================================================

from langchain_core.documents import Document

from langchain_huggingface import HuggingFaceEmbeddings

from langchain_community.vectorstores import FAISS

from langchain_community.retrievers import BM25Retriever

from langchain.retrievers import EnsembleRetriever

from langchain_groq import ChatGroq

from langchain_core.prompts import PromptTemplate

# =====================================================
# GROQ API KEY
# =====================================================

os.environ["GROQ_API_KEY"] = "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"

# =====================================================
# CREATE LLM
# =====================================================

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)

# =====================================================
# SAMPLE ENTERPRISE DOCUMENTS
# =====================================================

documents = [

    Document(
        page_content="""
        ASME B31.3 standards apply
        to industrial piping systems.
        """
    ),

    Document(
        page_content="""
        Project Atlas experienced
        engineering delays due to
        vendor shortages.
        """
    ),

    Document(
        page_content="""
        Pressure valve inspections
        are required every 6 months.
        """
    ),

    Document(
        page_content="""
        Vendor DeltaCorp failed
        to deliver valves on time.
        """
    )
]

# =====================================================
# EMBEDDING MODEL
# =====================================================

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# =====================================================
# VECTOR DATABASE (SEMANTIC SEARCH)
# =====================================================

vectorstore = FAISS.from_documents(
    documents,
    embeddings
)

vector_retriever = vectorstore.as_retriever(
    search_kwargs={"k": 2}
)

# =====================================================
# BM25 KEYWORD RETRIEVER
# =====================================================

bm25_retriever = BM25Retriever.from_documents(
    documents
)

bm25_retriever.k = 2

# =====================================================
# HYBRID RETRIEVER
# =====================================================

hybrid_retriever = EnsembleRetriever(
    retrievers=[
        vector_retriever,
        bm25_retriever
    ],
    weights=[0.5, 0.5]
)

# =====================================================
# RAG PROMPT
# =====================================================

prompt = PromptTemplate(
    input_variables=["context", "question"],
    template="""
    You are an enterprise AI assistant.

    IMPORTANT:
    - Use ONLY provided context
    - Do NOT hallucinate

    Context:
    {context}

    Question:
    {question}
    """
)

# =====================================================
# MAIN HYBRID RAG FUNCTION
# =====================================================

def hybrid_rag(query):

    print("\n===================================")
    print("USER QUERY")
    print("===================================")

    print(query)

    # =============================================
    # HYBRID RETRIEVAL
    # =============================================

    retrieved_docs = hybrid_retriever.invoke(
        query
    )

    print("\n===================================")
    print("HYBRID RETRIEVAL RESULTS")
    print("===================================")

    context = ""

    for i, doc in enumerate(retrieved_docs):

        print(f"\nDOCUMENT {i+1}:")

        print(doc.page_content)

        context += doc.page_content + "\n"

    # =============================================
    # RAG CHAIN
    # =============================================

    chain = prompt | llm

    response = chain.invoke({
        "context": context,
        "question": query
    })

    print("\n===================================")
    print("FINAL RESPONSE")
    print("===================================")

    print(response.content)

# =====================================================
# MAIN
# =====================================================

if __name__ == "__main__":

    query = """
    What ASME standards apply
    to piping systems?
    """

    hybrid_rag(query)