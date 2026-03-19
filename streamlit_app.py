import streamlit as st
import chromadb
import requests
import os
import time
import json

# --- SETUP & CONFIG ---
st.set_page_config(
    page_title="Teaching Assistant RAG",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

CHROMA_PATH = "chroma_db"
COLLECTION_NAME = "teaching_assistant"
EMBEDDING_MODEL = "bge-m3"
LLM_MODEL = "llama3"

# --- HELPER FUNCTIONS ---
def create_embedding(text):
    try:
        r = requests.post("http://localhost:11434/api/embed", json={
            "model": EMBEDDING_MODEL,
            "input": [text]
        })
        r.raise_for_status()
        return r.json().get('embeddings', [])[0]
    except Exception as e:
        st.error(f"Embedding error: {e}")
        return None

def generate_answer(query, context):
    prompt = f"""
    You are an expert Teaching Assistant. Use the provided context to answer the student's question accurately and clearly.
    If the context doesn't contain the answer, say "I don't have enough information from the transcripts to answer that." 
    Always mention which output file you are referencing if possible.

    Context:
    {context}

    Question: {query}
    Answer:
    """
    try:
        r = requests.post("http://localhost:11434/api/generate", json={
            "model": LLM_MODEL,
            "prompt": prompt,
            "stream": True # Streaming for better UX
        })
        r.raise_for_status()
        return r
    except Exception as e:
        st.error(f"LLM error: {e}")
        return None

# --- UI COMPONENTS ---
st.title("🎓 Teaching Assistant AI")
st.markdown("Your RAG-powered companion for navigating course transcripts.")

# Sidebar for Stats & Controls
with st.sidebar:
    st.header("⚙️ Configuration")
    st.info(f"Embeddings: `{EMBEDDING_MODEL}`\nLLM: `{LLM_MODEL}`")
    
    # Sync Data Button
    if st.button("🔄 Sync Database"):
        with st.status("Ingesting new data...", expanded=True) as status:
            # Simple call to existing script logic
            os.system("python ingest_to_chroma.py")
            status.update(label="Sync Complete!", state="complete", expanded=False)
            st.rerun()

    # Database Info
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    try:
        collection = client.get_collection(name=COLLECTION_NAME)
        count = collection.count()
        st.success(f"Database contains `{count}` chunks.")
    except:
        st.warning("Database not initialized. Please run Sync.")

# Main Chat Interface
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User input
if query := st.chat_input("Ask about the material..."):
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    # Retrieval
    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        
        with st.spinner("Searching transcripts..."):
            query_emb = create_embedding(query)
            if query_emb:
                results = collection.query(query_embeddings=[query_emb], n_results=5)
                context_text = "\n---\n".join(results['documents'][0])
                sources = results['metadatas'][0]
                
                # Generation with streaming
                full_response = ""
                r = generate_answer(query, context_text)
                if r:
                    for line in r.iter_lines():
                        if line:
                            data = json.loads(line)
                            token = data.get("response", "")
                            full_response += token
                            response_placeholder.markdown(full_response + "▌")
                            if data.get("done"):
                                break
                    response_placeholder.markdown(full_response)
                
                # Show sources in an expander
                with st.expander("📚 View Sources"):
                    for i, source in enumerate(sources):
                        st.markdown(f"**Source {i+1}:** `{source['source']}` at `{source['start']}s`")
                        st.write(results['documents'][0][i])
                
                st.session_state.messages.append({"role": "assistant", "content": full_response})
