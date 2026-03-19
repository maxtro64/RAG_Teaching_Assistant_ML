import requests
import os
import json
import time
import pandas as pd

import joblib

# Set your embedding size for fallback
EMBEDDING_SIZE = 4096  # bge-m3 default

def create_embedding(text_list, retries=3):
    """Call Ollama API to create embeddings. Retry if empty."""
    for attempt in range(retries):
        try:
            r = requests.post("http://localhost:11434/api/embed", json={
                "model": "bge-m3",
                "input": text_list
            })
            r.raise_for_status()
            res_json = r.json()
            embeddings = res_json.get('embeddings', [])

            if len(embeddings) == len(text_list):
                return embeddings
            else:
                print(f"Warning: embeddings length mismatch! Attempt {attempt+1}/{retries}")
                print(f"Requested {len(text_list)}, got {len(embeddings)}")
                time.sleep(1)  # wait a bit before retry

        except Exception as e:
            print(f"API error: {e}, attempt {attempt+1}/{retries}")
            time.sleep(1)

    # Fallback: return zero embeddings to prevent crash
    print("Using fallback zero embeddings.")
    return [[0.0]*EMBEDDING_SIZE for _ in text_list]


# Folder with JSONs
jsons = os.listdir('json')
my_dicts = []
chunk_id = 0

for js in jsons:
    with open(f"json/{js}", "r", encoding="utf-8") as f:
        content = json.load(f)
    print(f"Current file no {js}")
    for chunk in content["chunks"]:
        # Optional: truncate long texts if necessary
        text = chunk['text'][:3000]
        emb = create_embedding([text])[0]  # safe
        chunk['chunk_id'] = chunk_id
        chunk['embedding'] = emb
        chunk['full_text'] = full_text
        chunk_id += 1
        my_dicts.append(chunk)
        print(f"Processed chunk {chunk_id}")
    
# Save all chunks with embeddings
# with open("all_chunks_with_embeddings.json", "w", encoding="utf-8") as f:
#     json.dump(my_dicts, f, indent=2, ensure_ascii=False)


df=pd.DataFrame.from_records(my_dicts)
joblib.dump(df,'embeddings.joblib')


print(df)
print(f"All done! Total chunks: {len(my_dicts)}")
