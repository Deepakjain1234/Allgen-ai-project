import os

# =========================================================
# REQUIRED INSTALLATION
# =========================================================
#
# pip install langchain
# pip install langchain-core
# pip install langchain-groq
#
# =========================================================

# =========================================================
# IMPORTS
# =========================================================

from langchain_core.tools import tool

from langchain_groq import ChatGroq

from langchain.agents import (
    create_tool_calling_agent,
    AgentExecutor
)

from langchain_core.prompts import ChatPromptTemplate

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
# TOOL 1 — WEATHER TOOL
# =========================================================

@tool
def get_weather(city: str) -> str:
    """
    Get weather information for a city.
    Use this when user asks about weather.
    """

    print("\n[TOOL EXECUTED]")
    print("get_weather()")

    return f"""
    Weather in {city}:
    Temperature: 32°C
    Condition: Sunny
    """

# =========================================================
# TOOL 2 — STOCK TOOL
# =========================================================

@tool
def get_stock_price(company: str) -> str:
    """
    Get stock price information for a company.
    Use this when user asks about stock market or share price.
    """

    print("\n[TOOL EXECUTED]")
    print("get_stock_price()")

    return f"""
    Current stock price of {company}:
    $245.50
    """

# =========================================================
# TOOL 3 — MATH TOOL
# =========================================================

@tool
def calculator(expression: str) -> str:
    """
    Solve mathematical expressions.
    Use this when user asks mathematical calculations.
    """

    print("\n[TOOL EXECUTED]")
    print("calculator()")

    try:
        result = eval(expression)

        return f"""
        Result of {expression} = {result}
        """

    except Exception as e:

        return f"Error: {str(e)}"

# =========================================================
# LIST OF TOOLS
# =========================================================

tools = [
    get_weather,
    get_stock_price,
    calculator
]

# =========================================================
# PROMPT
# =========================================================

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """
            You are an intelligent AI assistant.

            You have access to multiple tools.

            IMPORTANT:
            - Select the correct tool automatically
            - Use ONLY one tool at a time
            - Generate professional response
            """
        ),

        ("human", "{input}"),

        ("placeholder", "{agent_scratchpad}")
    ]
)

# =========================================================
# CREATE AGENT
# =========================================================

agent = create_tool_calling_agent(
    llm=llm,
    tools=tools,
    prompt=prompt
)

# =========================================================
# CREATE AGENT EXECUTOR
# =========================================================

agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True
)

# =========================================================
# MAIN LOOP
# =========================================================

def main():

    print("\n===================================")
    print("MULTI-TOOL AGENTIC AI SYSTEM")
    print("===================================")

    while True:

        user_input = input("\nUser: ")

        if user_input.lower() == "exit":
            break

        print("\n===================================")
        print("AI PROCESSING")
        print("===================================")

        response = agent_executor.invoke(
            {
                "input": user_input
            }
        )

        print("\n===================================")
        print("FINAL RESPONSE")
        print("===================================")

        print(response["output"])

# =========================================================
# RUN APPLICATION
# =========================================================

if __name__ == "__main__":

    main()