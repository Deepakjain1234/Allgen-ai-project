import streamlit as st
from dotenv import load_dotenv

from langchain_groq import ChatGroq

from langchain_community.utilities import ArxivAPIWrapper, WikipediaAPIWrapper
from langchain_community.tools import (
    ArxivQueryRun,
    WikipediaQueryRun,
    DuckDuckGoSearchRun
)

from langchain.agents import create_agent
from langchain_core.tools import tool

load_dotenv()

# -------------------- BASE TOOLS --------------------

arxiv_base = ArxivQueryRun(
    api_wrapper=ArxivAPIWrapper(top_k_results=1, doc_content_chars_max=200)
)

wiki_base = WikipediaQueryRun(
    api_wrapper=WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=200)
)

search_base = DuckDuckGoSearchRun()

# -------------------- WRAPPED TOOLS --------------------

@tool
def search(query: str = "") -> str:
    """Search the web for current information. Always pass 'query'."""
    return search_base.run(query)


@tool
def wikipedia(query: str = "", title: str = "") -> str:
    """
    Search Wikipedia.
    Use 'query' parameter. If 'title' is provided, it will be used as query.
    """
    q = query if query else title
    return wiki_base.run(q)


@tool
def arxiv(query: str = "") -> str:
    """Search Arxiv for research papers. Always pass 'query'."""
    return arxiv_base.run(query)


tools = [search, wikipedia, arxiv]

# -------------------- UI --------------------

st.set_page_config(page_title="LangChain Search Chat", layout="wide")

st.title("🔎 AI Search Chat (Groq Fixed)")

api_key = st.sidebar.text_input("Enter Groq API Key", type="password")

# -------------------- SESSION --------------------

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": "Hi! I can search the web, Wikipedia, and Arxiv 🚀"
        }
    ]

for msg in st.session_state.messages:
    st.chat_message(msg["role"]).write(msg["content"])

# -------------------- INPUT --------------------

if prompt := st.chat_input("Ask something..."):

    st.session_state.messages.append({"role": "user", "content": prompt})
    st.chat_message("user").write(prompt)

    if not api_key:
        st.warning("Enter API key")
        st.stop()

    # ✅ FIXED MODEL (ONLY CHANGE)
    llm = ChatGroq(
        groq_api_key=api_key,
        model_name="meta-llama/llama-4-scout-17b-16e-instruct"   # ✅ CORRECT
    )

    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=(
            "You are a helpful assistant. "
            "Use ONLY these tools: search, wikipedia, arxiv. "
            "Do not call any other tool."
        )
    )

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):

            response = agent.invoke({
                "messages": [
                    {"role": "user", "content": prompt}
                ]
            })

            output = response["messages"][-1].content

            st.session_state.messages.append(
                {"role": "assistant", "content": output}
            )

            st.write(output)