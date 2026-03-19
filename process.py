import pandas as pd
import joblib
import requests
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import time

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
                time.sleep(1)

        except Exception as e:
            print(f"API error: {e}, attempt {attempt+1}/{retries}")
            time.sleep(1)

    print("Using fallback zero embeddings.")
    return [[0.0]*EMBEDDING_SIZE for _ in text_list]

# Load your embedded chunks
df = joblib.load('embeddings.joblib')  # fix: only filename

# Ask user
incoming_query = input("Ask a question: ")

# Create embedding for the query
question_embedding = create_embedding([incoming_query])[0]

# Compute cosine similarity
emb_matrix = np.vstack(df['embedding'].values)  # convert to matrix
similarities = cosine_similarity(emb_matrix, [question_embedding]).flatten()  # call flatten()

# Get top-k results
top_results = 3
max_idx = similarities.argsort()[::-1][:top_results]

# Show results
new_df = df.iloc[max_idx]
print(new_df[[ 'number', 'text']])
