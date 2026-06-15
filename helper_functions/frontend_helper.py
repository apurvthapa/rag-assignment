import streamlit as st
import uuid
from workflows.rag_workflow import rag

def generate_thread_id():
    thread_id = str(uuid.uuid4())
    return thread_id

def reset_chat():
    thread_id = generate_thread_id()
    st.session_state["thread_id"] = thread_id
    add_thread(st.session_state["thread_id"])
    st.session_state["message_history"] = []

def add_thread(thread_id):
    if not any(chat["thread_id"] == thread_id for chat in st.session_state["chat_threads"]):
        st.session_state["chat_threads"].append(
            {
                "name": f"Chat-{len(st.session_state['chat_threads']) + 1}",
                "thread_id": thread_id
            }
        )
def load_conversation(thread_id):
    state = rag.get_state(config = {"configurable": {"thread_id": thread_id}})
    return state.values.get('messages', [])
