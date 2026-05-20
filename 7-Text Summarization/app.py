import validators
import streamlit as st
import re
import time

from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq
from langchain_community.document_loaders import UnstructuredURLLoader
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from youtube_transcript_api import YouTubeTranscriptApi

# -----------------------------
# Streamlit UI
# -----------------------------
st.set_page_config(page_title="LangChain: Summarize Text", page_icon="🦜")
st.title("🦜 LangChain: Summarize Text From YT or Website")

with st.sidebar:
    groq_api_key = st.text_input("Groq API Key", type="password")

url = st.text_input("Enter URL")

# -----------------------------
# LLM
# -----------------------------
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    groq_api_key=groq_api_key
)

prompt = PromptTemplate.from_template("""
Provide a summary of the following content in 300 words:

Content:
{text}
""")

parser = StrOutputParser()

# -----------------------------
# Extract YouTube ID
# -----------------------------
def get_video_id(url):
    pattern = r"(?:v=|\/)([0-9A-Za-z_-]{11}).*"
    match = re.search(pattern, url)
    return match.group(1) if match else None

# -----------------------------
# RETRY FUNCTION (🔥 CORE FIX)
# -----------------------------
def safe_invoke(chain, input_data, max_retries=5):
    delay = 2

    for attempt in range(max_retries):
        try:
            return chain.invoke(input_data)

        except Exception as e:
            error_msg = str(e)

            # Handle rate limit / 429
            if "429" in error_msg or "rate limit" in error_msg.lower():
                time.sleep(delay)
                delay *= 2  # exponential backoff

            # Handle token/context limit
            elif "context" in error_msg.lower() or "token" in error_msg.lower():
                raise Exception("TOKEN_LIMIT")

            else:
                raise e

    raise Exception("Max retries exceeded")

# -----------------------------
# Button
# -----------------------------
if st.button("Summarize"):

    if not groq_api_key or not url:
        st.error("Please enter API key and URL")

    elif not validators.url(url):
        st.error("Invalid URL")

    else:
        try:
            with st.spinner("Processing..."):

                # -----------------------------
                # LOAD CONTENT
                # -----------------------------
                if "youtube.com" in url or "youtu.be" in url:
                    video_id = get_video_id(url)

                    if not video_id:
                        st.error("Invalid YouTube URL")
                        st.stop()

                    api = YouTubeTranscriptApi()
                    fetched = api.fetch(video_id)
                    text = " ".join([item.text for item in fetched])

                else:
                    loader = UnstructuredURLLoader(
                        urls=[url],
                        ssl_verify=False,
                        headers={"User-Agent": "Mozilla/5.0"}
                    )

                    docs = loader.load()

                    if not docs:
                        st.error("No content found")
                        st.stop()

                    text = "\n\n".join([doc.page_content for doc in docs])

                # -----------------------------
                # INITIAL SPLIT
                # -----------------------------
                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=2000,
                    chunk_overlap=200
                )

                chunks = splitter.split_text(text)

                # -----------------------------
                # CHAIN
                # -----------------------------
                chain = prompt | llm | parser

                summaries = []

                for chunk in chunks:
                    try:
                        result = safe_invoke(chain, {"text": chunk})
                        summaries.append(result)

                    except Exception as e:
                        # 🔥 TOKEN LIMIT HANDLING
                        if str(e) == "TOKEN_LIMIT":
                            st.warning("⚠️ Chunk too large, splitting further...")

                            sub_splitter = RecursiveCharacterTextSplitter(
                                chunk_size=1000,
                                chunk_overlap=100
                            )

                            sub_chunks = sub_splitter.split_text(chunk)

                            for sub_chunk in sub_chunks:
                                result = safe_invoke(chain, {"text": sub_chunk})
                                summaries.append(result)

                        else:
                            raise e

                # -----------------------------
                # FINAL SUMMARY
                # -----------------------------
                final_summary = "\n\n".join(summaries)

                st.success("✅ Summary Generated")
                st.write(final_summary)

        except Exception as e:
            st.exception(e)