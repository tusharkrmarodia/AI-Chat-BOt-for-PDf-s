import streamlit as st
from src.pdf_processor import process_pdf
import os
from src.rag import answer_question

# Page settings
st.set_page_config(
    page_title="Medical AI Assistant",
    page_icon="🏥",
    layout="wide"
)

with st.sidebar:

    st.title("🏥 Medical AI Assistant")
    

    st.markdown("---")

    st.markdown("""
    ### Tech Stack

    - LangChain
    - ChromaDB
    - HuggingFace BGE Embeddings
    - Groq Llama 3
    - Streamlit
    """)

    st.markdown("---")
    uploaded_file = st.file_uploader(
    "Upload PDF",
    type=["pdf"]
)
    if uploaded_file:

        if st.button("📄 Process PDF"):

            save_path = os.path.join(
                "data",
                uploaded_file.name
            )

            with open(save_path, "wb") as f:

                f.write(uploaded_file.getbuffer())

            chunks = process_pdf(save_path)

            st.success(
                f"PDF processed successfully! ({chunks} chunks)"
            )

    if st.button("🗑️ Clear Chat"):

        st.session_state.messages = []

        st.rerun()

        

# Title
st.title("🏥 AI Medical Assistant")
st.caption(
    "Ask medical questions and receive context-aware answers grounded in uploaded medical documents."
)
col1, col2, col3 = st.columns(3)
col4, col5 = st.columns(2)

with col4:
    st.metric("Documents", "2 PDFs")

with col5:
    st.metric("RAG Pipeline", "Active")

with col1:
    st.metric("Vector Store", "ChromaDB")

with col2:
    st.metric("LLM", "Llama 3 70B")

with col3:
    st.metric("Embeddings Model", "BGE Small")



st.markdown("Ask questions based on your medical documents.")

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# User input
user_prompt = st.chat_input("Ask a medical question...")

if user_prompt:

    # Store user message
    st.session_state.messages.append(
        {
            "role": "user",
            "content": user_prompt
        }
    )

    # Show user message
    with st.chat_message("user"):
        st.write(user_prompt)

    # Generate answer
    with st.spinner("Searching documents..."):
        response = answer_question(user_prompt)
        answer = response["answer"]
        sources = response["sources"]

    # Show assistant response
    with st.chat_message("assistant"):
        st.write(answer)
        

        if len(sources) > 0:

                 with st.expander("Sources Used"):

                    for i, source in enumerate(sources, start=1):

                        st.markdown(f"### Source {i}")

                        st.write(source.page_content[:500])

    # Save assistant response
    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )