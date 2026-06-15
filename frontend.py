import streamlit as st
from langchain_core.messages import HumanMessage

from workflows.rag_workflow import rag
from helper_functions.frontend_helper import (
    generate_thread_id,
    reset_chat,
    add_thread,
    load_conversation,
)

# -----------------------------
# Session Setup
# -----------------------------

if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = []

add_thread(st.session_state["thread_id"])

# -----------------------------
# Sidebar
# -----------------------------

st.sidebar.title("Apurv's RAG ChatBot")

if st.sidebar.button("New Chat"):
    reset_chat()

st.sidebar.header("My Conversations")

for chat in st.session_state["chat_threads"][::-1]:

    if st.sidebar.button(chat["name"]):

        st.session_state["thread_id"] = chat["thread_id"]

        messages = load_conversation(chat["thread_id"])

        temp_messages = []

        for message in messages:

            role = "user" if isinstance(message, HumanMessage) else "assistant"

            temp_messages.append(
                {
                    "role": role,
                    "content": message.content,
                    "industry": message.additional_kwargs.get(
                        "industry", []
                    ),
                    "url": message.additional_kwargs.get(
                        "url", []
                    ),
                }
            )

        st.session_state["message_history"] = temp_messages

# -----------------------------
# Render Chat History
# -----------------------------

for message in st.session_state["message_history"]:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            if message.get("industry"):
                with st.expander("Industry"):
                    for industry in message["industry"]:
                        st.write(industry)

            if message.get("url"):
                with st.expander("References"):
                    for url in message["url"]:
                        st.write(url)

# -----------------------------
# User Input
# -----------------------------

user_input = st.chat_input("Type Here")

if user_input:

    # Display user message immediately

    st.session_state["message_history"].append(
        {
            "role": "user",
            "content": user_input,
        }
    )

    with st.chat_message("user"):
        st.markdown(user_input)

    CONFIG = {
        "configurable": {
            "thread_id": st.session_state["thread_id"]
        }
    }

    response = rag.invoke(
        {
            "user_query": user_input,
            "messages": [
                HumanMessage(content=user_input)
            ],
        },
        config=CONFIG,
    )

    ai_message = (
        response.get("answer")
        or response.get("guardrail_error_message")
        or "Sorry, I could not generate a response."
    )

    industries = response.get("industry", [])
    urls = response.get("url", [])

    with st.chat_message("assistant"):

        st.markdown(ai_message)

        if industries:
            with st.expander("Industry"):
                for industry in industries:
                    st.write(industry)

        if urls:
            with st.expander("References"):
                for url in urls:
                    st.write(url)

    st.session_state["message_history"].append(
        {
            "role": "assistant",
            "content": ai_message,
            "industry": industries,
            "url": urls,
        }
    )