import chromadb
import requests
import json

# Configuration
CHROMA_PATH = "chroma_db"
COLLECTION_NAME = "teaching_assistant"
EMBEDDING_MODEL = "bge-m3"
LLM_MODEL = "llama3" # Or whatever model you have in Ollama

def create_embedding(text):
    """Call Ollama API to create a query embedding."""
    try:
        r = requests.post("http://localhost:11434/api/embed", json={
            "model": EMBEDDING_MODEL,
            "input": [text]
        })
        r.raise_for_status()
        return r.json().get('embeddings', [])[0]
    except Exception as e:
        print(f"Embedding API error: {e}")
        return None

def generate_answer(query, context):
    """Call Ollama Chat API to generate an answer based on context."""
    prompt = f"""
    You are a helpful Teaching Assistant. Use the following pieces of context to answer the question at the end. 
    If you don't know the answer, just say that you don't know, don't try to make up an answer.
    Keep the answer concise and cite the sources if possible.

    Context:
    {context}

    Question: {query}
    Answer:
    """
    
    try:
        r = requests.post("http://localhost:11434/api/generate", json={
            "model": LLM_MODEL,
            "prompt": prompt,
            "stream": False
        })
        r.raise_for_status()
        return r.json().get('response', "Error generating response.")
    except Exception as e:
        return f"LLM API error: {e}"

def ask():
    # Initialize ChromaDB
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_collection(name=COLLECTION_NAME)
    
    query = input("\nAsk your Teaching Assistant: ")
    if not query:
        return

    print("🔍 Searching context...")
    query_emb = create_embedding(query)
    
    if query_emb is None:
        print("Error: Could not retrieve embedding for the query.")
        return

    # Retrieve relevant chunks (top 5)
    results = collection.query(
        query_embeddings=[query_emb],
        n_results=5
    )
    
    # Combine context
    context_list = results['documents'][0]
    sources = results['metadatas'][0]
    
    context_text = "\n---\n".join(context_list)
    
    print("🧠 Generating answer...")
    answer = generate_answer(query, context_text)
    
    print("\n" + "="*50)
    print("ASSISTANT'S RESPONSE:")
    print(answer)
    print("="*50)
    
    # Show sources
    print("\nSources used:")
    for i, source in enumerate(sources):
        print(f"{i+1}. {source['source']} (at {source['start']}s)")

if __name__ == "__main__":
    try:
        ask()
    except Exception as e:
        print(f"\nAn error occurred: {e}")
        print("Note: Make sure Ollama is running and you have ingested data using 'ingest_to_chroma.py' first.")
