import os
from typing import TypedDict

# =========================================================
# IMPORTS
# =========================================================

from langchain_groq import ChatGroq

from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate

from langchain_community.vectorstores import FAISS

from langchain_huggingface import HuggingFaceEmbeddings

from langgraph.graph import StateGraph, END

# PDF IMPORTS
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer
)

from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import letter

# =========================================================
# GROQ API KEY
# =========================================================

os.environ["GROQ_API_KEY"] = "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"

# =========================================================
# CREATE LLM
# =========================================================

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0
)

# =========================================================
# EMBEDDINGS
# =========================================================

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# =========================================================
# SAMPLE DOCUMENTS
# =========================================================

documents = [
    {
        "content": """
        Project Atlas experienced engineering delays
        due to vendor shortages and late material delivery.
        """,
        "metadata": {
            "project": "Atlas",
            "department": "Engineering"
        }
    },
    {
        "content": """
        ASME B31.3 standards apply to industrial piping systems.
        Pressure valve inspections are required every 6 months.
        """,
        "metadata": {
            "project": "Atlas",
            "department": "Compliance"
        }
    },
    {
        "content": """
        Vendor DeltaCorp failed to deliver pressure valves
        on the scheduled timeline.
        """,
        "metadata": {
            "project": "Atlas",
            "department": "Procurement"
        }
    }
]

# =========================================================
# CREATE DOCUMENTS
# =========================================================

docs = []

for d in documents:
    docs.append(
        Document(
            page_content=d["content"],
            metadata=d["metadata"]
        )
    )

# =========================================================
# VECTOR STORE
# =========================================================

vectorstore = FAISS.from_documents(
    docs,
    embeddings
)

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)

# =========================================================
# STATE
# =========================================================

class AgentState(TypedDict):
    query: str
    plan: str
    retrieved_context: str
    rag_response: str
    validated_response: str
    final_response: str

# =========================================================
# PLANNER AGENT
# =========================================================

planner_prompt = PromptTemplate(
    input_variables=["query"],
    template="""
    You are an enterprise planning agent.

    Analyze the query and determine:
    1. Required information
    2. Relevant engineering department
    3. Whether retrieval is required

    Query:
    {query}
    """
)

def planner_agent(state: AgentState):

    print("\n===== PLANNER AGENT =====")

    chain = planner_prompt | llm

    response = chain.invoke({
        "query": state["query"]
    })

    state["plan"] = response.content

    print(state["plan"])

    return state

# =========================================================
# RETRIEVAL AGENT
# =========================================================

def retrieval_agent(state: AgentState):

    print("\n===== RETRIEVAL AGENT =====")

    results = retriever.invoke(state["query"])

    context = "\n".join([
        r.page_content for r in results
    ])

    state["retrieved_context"] = context

    print(context)

    return state

# =========================================================
# RAG GENERATION AGENT
# =========================================================

rag_prompt = PromptTemplate(
    input_variables=["context", "question"],
    template="""
    You are an enterprise engineering AI assistant.

    Use ONLY the provided context.

    Context:
    {context}

    Question:
    {question}
    """
)

def rag_generation_agent(state: AgentState):

    print("\n===== RAG GENERATION AGENT =====")

    chain = rag_prompt | llm

    response = chain.invoke({
        "context": state["retrieved_context"],
        "question": state["query"]
    })

    state["rag_response"] = response.content

    print(state["rag_response"])

    return state

# =========================================================
# VALIDATION AGENT
# =========================================================

validation_prompt = PromptTemplate(
    input_variables=["response", "context"],
    template="""
    Validate whether the response
    is grounded in the provided context.

    Context:
    {context}

    Response:
    {response}
    """
)

def validation_agent(state: AgentState):

    print("\n===== VALIDATION AGENT =====")

    chain = validation_prompt | llm

    response = chain.invoke({
        "response": state["rag_response"],
        "context": state["retrieved_context"]
    })

    state["validated_response"] = response.content

    print(state["validated_response"])

    return state

# =========================================================
# FINAL RESPONSE AGENT
# =========================================================

response_prompt = PromptTemplate(
    input_variables=["validated_data"],
    template="""
    Generate a professional final response.

    Validated Information:
    {validated_data}
    """
)

def final_response_agent(state: AgentState):

    print("\n===== FINAL RESPONSE AGENT =====")

    chain = response_prompt | llm

    response = chain.invoke({
        "validated_data": state["validated_response"]
    })

    state["final_response"] = response.content

    print(state["final_response"])

    return state

# =========================================================
# PDF GENERATION FUNCTION
# =========================================================

def generate_pdf(content, filename="final_response.pdf"):

    doc = SimpleDocTemplate(
        filename,
        pagesize=letter
    )

    styles = getSampleStyleSheet()

    elements = []

    title = Paragraph(
        "<b>Enterprise AI Response Report</b>",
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

    print(f"\nPDF generated successfully: {filename}")

# =========================================================
# BUILD LANGGRAPH
# =========================================================

workflow = StateGraph(AgentState)

workflow.add_node("planner", planner_agent)

workflow.add_node("retrieval", retrieval_agent)

workflow.add_node("rag_generation", rag_generation_agent)

workflow.add_node("validation", validation_agent)

workflow.add_node("final_response", final_response_agent)

workflow.set_entry_point("planner")

workflow.add_edge("planner", "retrieval")

workflow.add_edge("retrieval", "rag_generation")

workflow.add_edge("rag_generation", "validation")

workflow.add_edge("validation", "final_response")

workflow.add_edge("final_response", END)

app = workflow.compile()

# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    user_query = """
    What caused Project Atlas delays
    and what compliance standards apply?
    """

    initial_state = {
        "query": user_query,
        "plan": "",
        "retrieved_context": "",
        "rag_response": "",
        "validated_response": "",
        "final_response": ""
    }

    result = app.invoke(initial_state)

    print("\n===== FINAL RESULT =====")

    print(result["final_response"])

    # GENERATE PDF
    generate_pdf(result["final_response"])