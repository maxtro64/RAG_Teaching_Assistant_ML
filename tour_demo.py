import chromadb
import requests
import json

# Configuration
CHROMA_PATH = "chroma_db"
COLLECTION_NAME = "teaching_assistant"
EMBEDDING_MODEL = "bge-m3"
LLM_MODEL = "llama3"

def create_embedding(text):
    try:
        r = requests.post("http://localhost:11434/api/embed", json={
            "model": EMBEDDING_MODEL,
            "input": [text]
        })
        r.raise_for_status()
        return r.json().get('embeddings', [])[0]
    except Exception as e:
        return None

def generate_answer(query, context):
    prompt = f"Context:\n{context}\n\nQuestion: {query}\nAnswer:"
    try:
        r = requests.post("http://localhost:11434/api/generate", json={
            "model": LLM_MODEL,
            "prompt": prompt,
            "stream": False
        })
        r.raise_for_status()
        return r.json().get('response', "Error.")
    except Exception as e:
        return str(e)

def demo():
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_collection(name=COLLECTION_NAME)
    
    query = "Who is Kylie Ying?"
    print(f"1. Query: '{query}'")
    
    print("2. 🔍 Retrieving from ChromaDB...")
    query_emb = create_embedding(query)
    results = collection.query(query_embeddings=[query_emb], n_results=2)
    
    context = "\n".join(results['documents'][0])
    print(f"   Found {len(results['documents'][0])} relevant chunks.")
    
    print("3. 🧠 Generating LLM Answer...")
    answer = generate_answer(query, context)
    
    print("\n--- FINAL RESULT ---")
    print(answer)
    print("--------------------")

if __name__ == "__main__":
    demo()
