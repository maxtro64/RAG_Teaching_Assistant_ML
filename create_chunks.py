import whisper 
import json
import os

# Get all audio files inside "audios" folder
audios = os.listdir("audios")

# Load model once
model = whisper.load_model("small")

for audio in audios:
    fileno = os.path.splitext(audio)[0]  # safer than split('.')
    print(f"Processing: {fileno}")

    # Correct audio path
    audio_path = f"C:/Users/91639/books-project/Projects/Rag_teaching_assistant/audios/{audio}"

    # Transcribe
    result = model.transcribe(audio=audio_path,
                              language="en",
                              task="translate")

    # Print only first 200 chars of text (to avoid spamming console)
    print(result["text"][:200], "...")

    # Collect segments
    chunks = []
    for segment in result["segments"]:
        chunks.append({
            "number": fileno,   # fixed (string, not set)
            "start": segment["start"],
            "end": segment["end"],
            "text": segment["text"]
        })

    # Add metadata
    chunks_with_metadata = {
        "chunks": chunks,
        "full_text": result["text"]
    }

    # Ensure folder exists
    os.makedirs("json", exist_ok=True)

    # Save JSON (use forward slash)
    out_path = f"json/{fileno}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(chunks_with_metadata, f, ensure_ascii=False, indent=2)

    print(f"✅ Saved {out_path}")
