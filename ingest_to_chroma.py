import chromadb
import json
import os
import requests
import time

# Configuration
CHROMA_PATH = "chroma_db"
COLLECTION_NAME = "teaching_assistant"
EMBEDDING_MODEL = "bge-m3"
JSON_FOLDER = "json"
BATCH_SIZE = 10 # Process 10 chunks at a time

def create_embeddings(text_list, retries=5):
    """Call Ollama API to create embeddings for a list of text chunks."""
    for attempt in range(retries):
        try:
            r = requests.post("http://localhost:11434/api/embed", json={
                "model": EMBEDDING_MODEL,
                "input": text_list
            }, timeout=60)
            r.raise_for_status()
            res_json = r.json()
            embeddings = res_json.get('embeddings', [])
            if len(embeddings) == len(text_list):
                return embeddings
            else:
                print(f"Warning: embedding length mismatch. Attempt {attempt+1}")
        except Exception as e:
            print(f"Embedding API error: {e}, attempt {attempt+1}/{retries}")
            time.sleep(2) # Wait longer between retries
    
    return None

def ingest():
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_or_create_collection(name=COLLECTION_NAME)
    
    if not os.path.exists(JSON_FOLDER):
        print(f"Error: Folder '{JSON_FOLDER}' not found.")
        return

    json_files = [f for f in os.listdir(JSON_FOLDER) if f.endswith('.json')]
    print(f"Found {len(json_files)} JSON files. Starting ingestion...")

    for json_file in json_files:
        with open(os.path.join(JSON_FOLDER, json_file), "r", encoding="utf-8") as f:
            data = json.load(f)
            
        chunks = data.get("chunks", [])
        if not chunks:
            continue
            
        print(f"Processing {json_file} ({len(chunks)} chunks)...")
        
        # Process in batches
        for i in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[i:i + BATCH_SIZE]
            # Truncate text for safety and performance
            batch_texts = [c["text"][:2000] for c in batch]
            
            # Get embeddings for the batch
            batch_embs = create_embeddings(batch_texts)
            
            if batch_embs is None:
                print(f"❌ Failed to get embeddings for batch starting at {i} in {json_file}. Skipping.")
                continue
                
            ids = [f"{json_file}_{i+j}" for j in range(len(batch))]
            metadatas = [{
                "source": json_file,
                "start": c.get("start", 0),
                "end": c.get("end", 0),
                "file_number": c.get("number", "unknown")
            } for c in batch]
            
            collection.add(
                ids=ids,
                embeddings=batch_embs,
                metadatas=metadatas,
                documents=batch_texts
            )
            print(f"  Processed batch {i // BATCH_SIZE + 1}/{(len(chunks) + BATCH_SIZE - 1) // BATCH_SIZE}")
            time.sleep(0.5) # Small delay between batches

        print(f"✅ Finished {json_file}")

    print("\n🎉 Ingestion complete!")

if __name__ == "__main__":
    ingest()
