import os
import asyncio

# =========================================================
# REQUIRED INSTALLATION
# =========================================================
#
# pip install semantic-kernel
# pip install openai
#
# =========================================================

# =========================================================
# IMPORTS
# =========================================================

from semantic_kernel import Kernel

from semantic_kernel.functions import kernel_function

from semantic_kernel.connectors.ai.open_ai import (
    OpenAIChatCompletion
)

from semantic_kernel.connectors.ai.function_choice_behavior import (
    FunctionChoiceBehavior
)

from semantic_kernel.connectors.ai.open_ai.prompt_execution_settings.open_ai_prompt_execution_settings import (
    OpenAIChatPromptExecutionSettings
)

from semantic_kernel.contents.chat_history import ChatHistory

# =========================================================
# OPENAI API KEY
# =========================================================

os.environ["OPENAI_API_KEY"] = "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"

# =========================================================
# CREATE KERNEL
# =========================================================

kernel = Kernel()

# =========================================================
# ADD AI SERVICE
# =========================================================

kernel.add_service(
    OpenAIChatCompletion(
        service_id="chat",
        ai_model_id="gpt-4o-mini",
        api_key=os.getenv("OPENAI_API_KEY")
    )
)

# =========================================================
# MULTI-TOOL PLUGIN
# =========================================================

class UtilityPlugin:

    # =====================================================
    # TOOL 1 — WEATHER TOOL
    # =====================================================

    @kernel_function(
        description="""
        Get weather information for a city.
        Use this tool when user asks about weather.
        """
    )
    def get_weather(
        self,
        city: str
    ) -> str:

        print("\n[TOOL EXECUTED]")
        print("get_weather()")

        return f"""
        Weather in {city}:
        Temperature: 32°C
        Condition: Sunny
        """

    # =====================================================
    # TOOL 2 — STOCK TOOL
    # =====================================================

    @kernel_function(
        description="""
        Get stock price information for a company.
        Use this tool when user asks about stock market
        or company stock price.
        """
    )
    def get_stock_price(
        self,
        company: str
    ) -> str:

        print("\n[TOOL EXECUTED]")
        print("get_stock_price()")

        return f"""
        Current stock price of {company}:
        $245.50
        """

    # =====================================================
    # TOOL 3 — CALCULATOR TOOL
    # =====================================================

    @kernel_function(
        description="""
        Solve mathematical calculations and expressions.
        Use this tool for math problems.
        """
    )
    def calculator(
        self,
        expression: str
    ) -> str:

        print("\n[TOOL EXECUTED]")
        print("calculator()")

        try:

            result = eval(expression)

            return f"""
            Result of {expression} = {result}
            """

        except Exception as e:

            return f"""
            Error:
            {str(e)}
            """

# =========================================================
# ADD PLUGIN
# =========================================================

kernel.add_plugin(
    UtilityPlugin(),
    plugin_name="utility"
)

# =========================================================
# EXECUTION SETTINGS
# =========================================================

settings = OpenAIChatPromptExecutionSettings()

# =========================================================
# ENABLE AUTO TOOL SELECTION
# =========================================================

settings.function_choice_behavior = (
    FunctionChoiceBehavior.Auto()
)

# =========================================================
# CHAT HISTORY
# =========================================================

chat_history = ChatHistory()

# =========================================================
# SYSTEM PROMPT
# =========================================================

system_prompt = """
You are an intelligent AI assistant.

You have access to multiple tools/functions.

IMPORTANT:
- Automatically select the correct tool
- Use tools whenever required
- Use ONLY one tool at a time
- Generate professional responses
"""

chat_history.add_system_message(
    system_prompt
)

# =========================================================
# MAIN AGENTIC AI LOOP
# =========================================================

async def main():

    print("\n===================================")
    print("SEMANTIC KERNEL AGENTIC AI SYSTEM")
    print("===================================")

    while True:

        user_query = input("\nUser: ")

        if user_query.lower() == "exit":
            break

        # =============================================
        # ADD USER MESSAGE
        # =============================================

        chat_history.add_user_message(
            user_query
        )

        # =============================================
        # GET CHAT SERVICE
        # =============================================

        chat_service = kernel.get_service(
            service_id="chat"
        )

        # =============================================
        # AI AUTOMATICALLY SELECTS TOOL
        # =============================================

        response = await chat_service.get_chat_message_content(
            chat_history=chat_history,
            settings=settings,
            kernel=kernel
        )

        # =============================================
        # ADD AI RESPONSE TO HISTORY
        # =============================================

        chat_history.add_assistant_message(
            str(response)
        )

        # =============================================
        # FINAL RESPONSE
        # =============================================

        print("\n===================================")
        print("FINAL AI RESPONSE")
        print("===================================")

        print(response)

# =========================================================
# RUN APPLICATION
# =========================================================

if __name__ == "__main__":

    asyncio.run(main())