import os
import asyncio

# =====================================================
# IMPORTS
# =====================================================

from semantic_kernel import Kernel

from semantic_kernel.functions import kernel_function

from semantic_kernel.connectors.ai.open_ai import (
    OpenAIChatCompletion
)

from semantic_kernel.connectors.ai.function_choice_behavior import (
    FunctionChoiceBehavior
)

from semantic_kernel.prompt_template import PromptTemplateConfig

from semantic_kernel.contents.chat_history import ChatHistory

from semantic_kernel.connectors.ai.open_ai.prompt_execution_settings.open_ai_prompt_execution_settings import (
    OpenAIChatPromptExecutionSettings
)

# VECTOR DB IMPORTS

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
# API KEY
# =====================================================

os.environ["OPENAI_API_KEY"] = "YOUR_OPENAI_API_KEY"

# =====================================================
# CREATE KERNEL
# =====================================================

kernel = Kernel()

# =====================================================
# ADD AI SERVICE
# =====================================================

kernel.add_service(
    OpenAIChatCompletion(
        service_id="chat",
        ai_model_id="gpt-4o-mini",
        api_key=os.getenv("OPENAI_API_KEY")
    )
)

# =====================================================
# SHARED MEMORY / STATE
# =====================================================

workflow_state = {
    "query": "",
    "retrieved_context": "",
    "final_response": ""
}

# =====================================================
# SAMPLE ENTERPRISE DOCUMENTS
# =====================================================

documents = [
    {
        "content": """
        Project Atlas experienced delays
        due to vendor shortages
        and late material delivery.
        """
    },
    {
        "content": """
        ASME B31.3 standards apply
        to industrial piping systems.
        """
    },
    {
        "content": """
        Pressure valve inspections
        are required every 6 months.
        """
    }
]

# =====================================================
# CREATE DOCUMENT OBJECTS
# =====================================================

docs = []

for d in documents:

    docs.append(
        Document(
            page_content=d["content"]
        )
    )

# =====================================================
# EMBEDDINGS
# =====================================================

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# =====================================================
# VECTOR DATABASE
# =====================================================

vectorstore = FAISS.from_documents(
    docs,
    embeddings
)

retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}
)

# =====================================================
# NATIVE PLUGIN
# =====================================================

class EngineeringPlugin:

    @kernel_function(
        description="Retrieve engineering documents"
    )
    def retrieve_documents(
        self,
        query: str
    ) -> str:

        results = retriever.invoke(query)

        context = "\n".join([
            r.page_content for r in results
        ])

        workflow_state["retrieved_context"] = context

        return context

    @kernel_function(
        description="Generate compliance report"
    )
    def generate_compliance_report(self):

        return """
        Compliance Report:
        ASME B31.3 standards verified.
        """

# =====================================================
# ADD PLUGIN TO KERNEL
# =====================================================

kernel.add_plugin(
    EngineeringPlugin(),
    plugin_name="engineering"
)

# =====================================================
# PROMPT FUNCTION — PLANNER AGENT
# =====================================================

planner_prompt = """
You are a planning agent.

Analyze the user query and determine:
1. What information is needed
2. Whether retrieval is needed
3. Which engineering domain applies

User Query:
{{$query}}
"""

planner_function = kernel.add_function(
    plugin_name="planner",
    function_name="plan_query",
    prompt=planner_prompt
)

# =====================================================
# PROMPT FUNCTION — VALIDATION AGENT
# =====================================================

validation_prompt = """
You are a validation agent.

Validate whether the response
is grounded in retrieved context.

Retrieved Context:
{{$context}}

Response:
{{$response}}
"""

validation_function = kernel.add_function(
    plugin_name="validator",
    function_name="validate_response",
    prompt=validation_prompt
)

# =====================================================
# PROMPT FUNCTION — FINAL RESPONSE AGENT
# =====================================================

response_prompt = """
You are an enterprise engineering AI assistant.

Generate professional response
using ONLY validated information.

Validated Information:
{{$validated}}
"""

response_function = kernel.add_function(
    plugin_name="response",
    function_name="generate_response",
    prompt=response_prompt
)

# =====================================================
# CHAT SETTINGS
# =====================================================

execution_settings = OpenAIChatPromptExecutionSettings()

# AUTO FUNCTION CALLING

execution_settings.function_choice_behavior = (
    FunctionChoiceBehavior.Auto()
)

# =====================================================
# PDF GENERATION
# =====================================================

def generate_pdf(content):

    doc = SimpleDocTemplate(
        "semantic_kernel_enterprise_report.pdf",
        pagesize=letter
    )

    styles = getSampleStyleSheet()

    elements = []

    title = Paragraph(
        "<b>Semantic Kernel Enterprise Report</b>",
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

    print("\nPDF GENERATED!")

# =====================================================
# MAIN WORKFLOW
# =====================================================

async def main():

    query = """
    What caused Project Atlas delays
    and what compliance standards apply?
    """

    workflow_state["query"] = query

    print("\n==============================")
    print("USER QUERY")
    print("==============================")

    print(query)

    # =================================================
    # STEP 1 — PLANNER FUNCTION
    # =================================================

    print("\n==============================")
    print("PLANNER AGENT")
    print("==============================")

    planner_result = await kernel.invoke(
        planner_function,
        query=query
    )

    print(planner_result)

    # =================================================
    # STEP 2 — TOOL/FUNCTION CALLING
    # =================================================

    print("\n==============================")
    print("ENGINEERING PLUGIN FUNCTION")
    print("==============================")

    engineering_plugin = kernel.plugins["engineering"]

    retrieval_function = engineering_plugin[
        "retrieve_documents"
    ]

    retrieved_context = await kernel.invoke(
        retrieval_function,
        query=query
    )

    print(retrieved_context)

    # =================================================
    # STEP 3 — RAG RESPONSE
    # =================================================

    rag_prompt = f"""
    You are an engineering assistant.

    Use ONLY provided context.

    Context:
    {retrieved_context}

    Question:
    {query}
    """

    rag_function = kernel.add_function(
        plugin_name="rag",
        function_name="generate_rag_response",
        prompt=rag_prompt
    )

    rag_response = await kernel.invoke(
        rag_function
    )

    print("\n==============================")
    print("RAG RESPONSE")
    print("==============================")

    print(rag_response)

    # =================================================
    # STEP 4 — VALIDATION AGENT
    # =================================================

    validated_response = await kernel.invoke(
        validation_function,
        context=retrieved_context,
        response=str(rag_response)
    )

    print("\n==============================")
    print("VALIDATION AGENT")
    print("==============================")

    print(validated_response)

    # =================================================
    # STEP 5 — FINAL RESPONSE AGENT
    # =================================================

    final_response = await kernel.invoke(
        response_function,
        validated=str(validated_response)
    )

    workflow_state["final_response"] = str(
        final_response
    )

    print("\n==============================")
    print("FINAL RESPONSE")
    print("==============================")

    print(final_response)

    # =================================================
    # STEP 6 — PDF GENERATION
    # =================================================

    generate_pdf(
        workflow_state["final_response"]
    )

    # =================================================
    # FINAL STATE
    # =================================================

    print("\n==============================")
    print("WORKFLOW STATE")
    print("==============================")

    print(workflow_state)

# =====================================================
# RUN APPLICATION
# =====================================================

if __name__ == "__main__":

    asyncio.run(main())