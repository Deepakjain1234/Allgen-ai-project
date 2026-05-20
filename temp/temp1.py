import os
import requests
import asyncio

from semantic_kernel import Kernel

from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

# PDF IMPORTS
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer
)

from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import letter

# =====================================================
# GROQ CONFIG
# =====================================================

GROQ_API_KEY = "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"

GROQ_MODEL = "openai/gpt-oss-120b"

# =====================================================
# SEMANTIC KERNEL
# =====================================================

kernel = Kernel()

# =====================================================
# HUGGINGFACE EMBEDDINGS
# =====================================================

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# =====================================================
# SAMPLE DOCUMENTS
# =====================================================

documents = [
    {
        "content": """
        Project Atlas experienced engineering delays
        due to vendor shortages and late material delivery.
        """,
        "metadata": {
            "project": "Atlas"
        }
    },
    {
        "content": """
        ASME B31.3 standards apply to industrial piping systems.
        Pressure valve inspections are required every 6 months.
        """,
        "metadata": {
            "project": "Atlas"
        }
    }
]

# =====================================================
# CREATE DOCUMENT OBJECTS
# =====================================================

docs = []

for d in documents:

    docs.append(
        Document(
            page_content=d["content"],
            metadata=d["metadata"]
        )
    )

# =====================================================
# VECTOR STORE
# =====================================================

vectorstore = FAISS.from_documents(
    docs,
    embeddings
)

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)

# =====================================================
# GROQ API CALL FUNCTION
# =====================================================

def ask_groq(prompt):

    url = "https://api.groq.com/openai/v1/chat/completions"

    headers = {
        "Authorization": f"Bearer {GROQ_API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": GROQ_MODEL,
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ],
        "temperature": 0
    }

    response = requests.post(
        url,
        headers=headers,
        json=payload
    )

    result = response.json()

    return result["choices"][0]["message"]["content"]

# =====================================================
# PDF GENERATION
# =====================================================

def generate_pdf(content):

    doc = SimpleDocTemplate(
        "semantic_kernel_groq_output.pdf",
        pagesize=letter
    )

    styles = getSampleStyleSheet()

    elements = []

    title = Paragraph(
        "<b>Semantic Kernel + Groq AI Report</b>",
        styles['Title']
    )

    elements.append(title)

    elements.append(Spacer(1, 20))

    body = Paragraph(
        content.replace("\n", "<br/>"),
        styles['BodyText']
    )

    elements.append(body)

    doc.build(elements)

    print("\nPDF Generated Successfully!")

# =====================================================
# PLANNER AGENT
# =====================================================

async def planner_agent(query):

    prompt = f"""
    You are a planning agent.

    Analyze:
    1. Required information
    2. Relevant engineering domain
    3. Whether retrieval is needed

    Query:
    {query}
    """

    response = ask_groq(prompt)

    print("\n===== PLANNER AGENT =====")
    print(response)

    return response

# =====================================================
# RETRIEVAL AGENT
# =====================================================

def retrieval_agent(query):

    results = retriever.invoke(query)

    context = "\n".join([
        r.page_content for r in results
    ])

    print("\n===== RETRIEVAL AGENT =====")
    print(context)

    return context

# =====================================================
# RAG GENERATION AGENT
# =====================================================

async def rag_agent(query, context):

    prompt = f"""
    You are an enterprise engineering AI assistant.

    IMPORTANT:
    - Use ONLY provided context
    - Do NOT hallucinate

    Context:
    {context}

    Question:
    {query}
    """

    response = ask_groq(prompt)

    print("\n===== RAG AGENT =====")
    print(response)

    return response

# =====================================================
# VALIDATION AGENT
# =====================================================

async def validation_agent(response_text, context):

    prompt = f"""
    Validate whether the response
    is grounded in the provided context.

    Context:
    {context}

    Response:
    {response_text}
    """

    response = ask_groq(prompt)

    print("\n===== VALIDATION AGENT =====")
    print(response)

    return response

# =====================================================
# FINAL RESPONSE AGENT
# =====================================================

async def final_response_agent(validated_text):

    prompt = f"""
    Generate professional enterprise response.

    Validated Information:
    {validated_text}
    """

    response = ask_groq(prompt)

    print("\n===== FINAL RESPONSE AGENT =====")
    print(response)

    return response

# =====================================================
# MAIN WORKFLOW
# =====================================================

async def main():

    query = """
    What caused Project Atlas delays
    and what compliance standards apply?
    """

    print("\n===== USER QUERY =====")
    print(query)

    # STEP 1 — PLANNING

    plan = await planner_agent(query)

    # STEP 2 — RETRIEVAL

    context = retrieval_agent(query)

    # STEP 3 — RAG

    rag_response = await rag_agent(
        query,
        context
    )

    # STEP 4 — VALIDATION

    validated_response = await validation_agent(
        rag_response,
        context
    )

    # STEP 5 — FINAL RESPONSE

    final_response = await final_response_agent(
        validated_response
    )

    print("\n===== FINAL RESPONSE =====")
    print(final_response)

    # STEP 6 — PDF

    generate_pdf(final_response)

# =====================================================
# RUN APPLICATION
# =====================================================

if __name__ == "__main__":

    asyncio.run(main())