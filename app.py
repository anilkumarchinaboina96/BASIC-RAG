"""Streamlit user interface for the HR Policy Assistant."""

import streamlit as st

from hr_assistant import config
from hr_assistant.pipeline import ask_hr_assistant, build_hr_assistant


st.set_page_config(
    page_title="HR Policy Assistant",
    page_icon="🏢",
    layout="wide",
)


@st.cache_resource(show_spinner=False)
def get_assistant():
    """Build the assistant once per Streamlit session."""
    config.check_api_keys()
    return build_hr_assistant()


def reset_conversation():
    """Clear the visible chat history."""
    st.session_state.messages = []


if "messages" not in st.session_state:
    st.session_state.messages = []


st.title("🏢 HR Policy Assistant")
st.caption("Ask questions about the HR policies available in the knowledge base.")

with st.sidebar:
    st.header("About")
    st.write(
        "This assistant searches the policy documents and uses retrieved "
        "context to answer your questions."
    )
    st.divider()
    st.subheader("Available topics")
    st.write(
        "- Attendance\n"
        "- Leave\n"
        "- Code of conduct\n"
        "- Recruitment\n"
        "- Performance"
    )
    st.divider()
    st.button("Clear conversation", use_container_width=True, on_click=reset_conversation)


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


sample_questions = [
    "What are the standard working hours?",
    "How do I apply for maternity leave?",
    "What leave types are available?",
    "How do I report workplace harassment?",
]

if not st.session_state.messages:
    st.subheader("Try an example")
    columns = st.columns(2)
    for index, question in enumerate(sample_questions):
        if columns[index % 2].button(question, use_container_width=True):
            st.session_state.pending_question = question


prompt = st.chat_input("Ask about an HR policy")
if "pending_question" in st.session_state:
    prompt = st.session_state.pop("pending_question")


if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Searching the policy documents..."):
            try:
                assistant = get_assistant()
                answer = ask_hr_assistant(assistant, prompt)
            except SystemExit:
                answer = (
                    "API keys are not configured. Add GROQ_API_KEY and "
                    "JINA_API_KEY to the `.env` file."
                )
            except Exception as exc:
                answer = f"Unable to answer the question: {exc}"

        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})