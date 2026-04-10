import json
import os
import re
import streamlit as st
from dotenv import load_dotenv
from openai import OpenAI
from moderation import contains_offensive_language
from validators import is_meaningful_book_request
import base64
import streamlit.components.v1 as components

from rag import index_books, retrieve_books, build_context
from tools import get_summary_by_title


load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


TOOLS = [
    {
        "type": "function",
        "name": "get_summary_by_title",
        "description": "Returns the full summary for an exact book title.",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {
                    "type": "string",
                    "description": "The exact title of the book"
                }
            },
            "required": ["title"],
            "additionalProperties": False
        }
    }
]


st.set_page_config(page_title="Smart Librarian", layout="centered")
st.title("📚 Smart Librarian")
st.write("Discover your next favorite book using AI.")

@st.cache_resource
def setup_index() -> str:
    index_books()
    return "ready"


setup_index()

def clean_text_for_tts(text: str) -> str:
    cleaned_text = text

    cleaned_text = re.sub(r"#{1,6}\s*", "", cleaned_text)
    cleaned_text = re.sub(r"\*\*(.*?)\*\*", r"\1", cleaned_text)
    cleaned_text = re.sub(r"\*(.*?)\*", r"\1", cleaned_text)
    cleaned_text = re.sub(r"`(.*?)`", r"\1", cleaned_text)
    cleaned_text = re.sub(r"\[(.*?)\]\((.*?)\)", r"\1", cleaned_text)
    cleaned_text = re.sub(r"\n{2,}", "\n", cleaned_text)

    return cleaned_text.strip()

def generate_speech(text: str, output_file: str = "response.mp3") -> str:
    cleaned_text = clean_text_for_tts(text)

    with client.audio.speech.with_streaming_response.create(
        model="gpt-4o-mini-tts",
        voice="alloy",
        input=cleaned_text
    ) as response:
        response.stream_to_file(output_file)

    return output_file

def extract_title_from_answer(answer: str) -> str:
    lines = answer.split("\n")

    for i, line in enumerate(lines):
        if "Recommended Book" in line or "Cartea recomandată" in line:
            if i + 1 < len(lines):
                return lines[i + 1].strip()

    return ""


def generate_book_image(title: str) -> str:
    prompt = f"A cinematic illustration representing the book '{title}', detailed, high quality, book cover style"

    result = client.images.generate(
        model="gpt-image-1",
        prompt=prompt,
        size="1024x1024"
    )

    image_base64 = result.data[0].b64_json

    image_bytes = base64.b64decode(image_base64)

    file_path = f"{title.replace(' ', '_')}.png"

    with open(file_path, "wb") as f:
        f.write(image_bytes)

    return file_path


def render_audio_controls(audio_file: str) -> None:
    with open(audio_file, "rb") as file:
        audio_bytes = file.read()

    audio_base64 = base64.b64encode(audio_bytes).decode("utf-8")

    audio_html = f"""
    <div style="margin-top: 10px; margin-bottom: 10px;">
        <audio id="smart-librarian-audio">
            <source src="data:audio/mp3;base64,{audio_base64}" type="audio/mp3">
            Your browser does not support the audio element.
        </audio>

        <button onclick="document.getElementById('smart-librarian-audio').play()"
                style="margin-right: 10px; padding: 8px 16px; cursor: pointer;">
            ▶ Play
        </button>

        <button onclick="
            const audio = document.getElementById('smart-librarian-audio');
            audio.pause();
            audio.currentTime = 0;
        "
                style="padding: 8px 16px; cursor: pointer;">
            ■ Stop
        </button>
    </div>
    """

    components.html(audio_html, height=80)


def run_recommendation_with_tool(user_query: str) -> tuple[str, str]:
    results = retrieve_books(user_query, n_results=3)
    context = build_context(results)

    first_response = client.responses.create(
        model="gpt-4.1-mini",
        input=[
            {
                "role": "system",
                "content": (
                    "You are a helpful AI librarian. "
                    "Use the retrieved context to recommend the single best matching book. "
                    "After choosing the book, call the function get_summary_by_title "
                    "with the exact title you selected. "
                    "Always answer in the same language as the user's message. "
                    "If the user writes in Romanian, answer fully in Romanian, including headings. "
                    "If the user writes in English, answer fully in English, including headings. "
                    "Do not invent facts that are not supported by the retrieved context or the tool output. "
                    "Format the final answer in clean Markdown using exactly three sections.\n\n"
                    "If the user writes in Romanian, use this structure:\n"
                    "## Cartea recomandată\n"
                    "<titlu>\n\n"
                    "## De ce se potrivește\n"
                    "<2-3 propoziții complete>\n\n"
                    "## Rezumat detaliat\n"
                    "<5-8 propoziții complete bazate doar pe output-ul tool-ului>\n\n"
                    "If the user writes in English, use this structure:\n"
                    "## Recommended Book\n"
                    "<title>\n\n"
                    "## Why it fits\n"
                    "<2-3 full sentences>\n\n"
                    "## Detailed Summary\n"
                    "<5-8 full sentences based only on the tool output>\n\n"
                    "Keep the answer clear, natural, and well formatted."
                )
            },
            {
                "role": "user",
                "content": (
                    f"User request: {user_query}\n\n"
                    f"Retrieved context:\n{context}"
                )
            }
        ],
        tools=TOOLS
    )

    tool_call = None

    for item in first_response.output:
        if item.type == "function_call" and item.name == "get_summary_by_title":
            tool_call = item
            break

    if tool_call is None:
        return first_response.output_text, context

    arguments = json.loads(tool_call.arguments)
    title = arguments["title"]

    full_summary = get_summary_by_title(title)

    second_response = client.responses.create(
        model="gpt-4.1-mini",
        previous_response_id=first_response.id,
        input=[
            {
                "type": "function_call_output",
                "call_id": tool_call.call_id,
                "output": json.dumps({
                    "title": title,
                    "summary": full_summary
                })
            }
        ]
    )

    return second_response.output_text, context


user_query = st.text_input(
    "What kind of book are you looking for?",
    placeholder="Example: I want a book about friendship and magic"
)



if st.button("Recommend a book"):
    if not user_query.strip():
        st.warning("Please enter a request first.")
    elif contains_offensive_language(user_query):
        st.warning("Please use respectful language and rephrase your request.")
    elif not is_meaningful_book_request(user_query):
        st.info(
            "I couldn't clearly understand what kind of book you're looking for. "
            "Please try to be more specific, for example: "
            "'I want a book about friendship and magic' or "
            "'Recommend me a book about war and survival'."
        )
    else:
        with st.spinner("Thinking..."):
            answer, context = run_recommendation_with_tool(user_query)

        st.markdown(answer)

        title = extract_title_from_answer(answer)

        if title:
            with st.spinner("Generating image..."):
                image_path = generate_book_image(title)

            st.subheader("🎨 Generated Book Cover")
            st.image(image_path)

        with st.spinner("Generating audio..."):
            audio_file = generate_speech(answer)

            st.subheader("🔊 Listen to the Recommendation")
            render_audio_controls(audio_file)

        with st.expander("Retrieved context used by the model"):
            st.text(context)