import whisper
import json


model=whisper.load_model("small")
result=model.transcribe(audio=r"C:\\Users\\91639\\books-project\\Projects\\Rag_teaching_assistant\\output000.mp3",
                                language="en",
                                task="translate")

print(result)

chunks=[]

for segment in result["segments"]:
    chunks.append({"start":segment["start"],"end":segment["end"],"text":segment["text"]})


print(chunks)


with open("output.json","w") as f:
    json.dump(chunks,f)