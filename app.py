import streamlit as st
from populate_database import run
from langchain_core.messages import HumanMessage, AIMessage
from query_data import query_rag

st.set_page_config(page_title="Local RAG Chatbot", layout="wide")

st.title("📄 Local Geeta Chatbot")

# Sidebar controls
with st.sidebar:
    st.header("Controls")

    if st.button("🔄 Rebuild Knowledge Base"):
        run(reset = True)
        st.success("Vector database rebuilt!")

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    if isinstance(msg, HumanMessage):
        st.chat_message("user").write(msg.content)
    else:
        st.chat_message("assistant").write(msg.content)

# User input
question = st.chat_input("Ask a question about your documents...")

if question:
    st.chat_message("user").write(question)
    st.session_state.messages.append(HumanMessage(content=question))

    response = query_rag(question)

    st.chat_message("assistant").write(response)
    st.session_state.messages.append(AIMessage(content=response))
