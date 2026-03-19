# 🎓 Teaching Assistant AI: RAG Transcript Assistant

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Ollama](https://img.shields.io/badge/Ollama-Local_LLM-orange.svg)](https://ollama.com/)

A powerful **Retrieval-Augmented Generation (RAG)** system designed to help students and educators navigate course transcripts with ease. Instead of scrubbing through hours of audio, simply ask a question and get a precise, cited answer instantly.

---

## 🌟 Key Features

- 🎙️ **Automated Transcription**  
  Converts audio lectures into text using OpenAI Whisper  

- 🔍 **Semantic Search**  
  Uses ChromaDB + BGE-M3 embeddings for accurate retrieval  

- 🧠 **Local LLM Reasoning**  
  Generates answers using Llama 3 via Ollama (privacy-focused)  

- 📄 **Smart Citations**  
  Answers include timestamps from original audio  

- 🔄 **Sync Engine**  
  One-click database sync for updated transcripts  

---

## 🛠️ Tech Stack

- **Frontend**: Streamlit  
- **Backend Logic**: Python  
- **Vector Database**: ChromaDB  
- **Embeddings**: BGE-M3  
- **LLM**: Llama 3 (via Ollama)  
- **Transcription**: OpenAI Whisper  

---

## 📂 Project Structure

```text
Rag_teaching_assistant/
│
├── audios/                # Input lecture audio files
├── db/                    # Vector database storage
├── streamlit_app.py       # Main Streamlit app
├── requirements.txt       # Dependencies
└── README.md
```

---

## 🚀 Installation & Setup

### 1. Prerequisites

- Python 3.10 or higher  
- Ollama installed and running  

---

### 2. Clone Repository

```bash
git clone https://github.com/maxtro64/Rag_teaching_assistant.git
cd Rag_teaching_assistant
```

---

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

### 4. Download Models

```bash
ollama pull bge-m3
ollama pull llama3
```

---

### 5. Run the Application

```bash
streamlit run streamlit_app.py
```

---

## 📖 How to Use

1. Add your lecture `.mp3` files to the `audios/` folder  
2. Open the Streamlit UI  
3. Click **"Sync Database"** to process files  
4. Ask questions in the chat interface  
5. Get answers with context and timestamps  

---

## 🧠 Learning & Growth

This project helped me:

- Understand and implement a full **RAG pipeline**
- Work with **vector databases (ChromaDB)** for semantic search  
- Integrate **multiple AI models (Whisper + BGE + Llama 3)**  
- Build **local AI systems** with privacy-first approach  
- Improve system design and real-world AI application skills  

---

## 🔮 Future Enhancements

- 📄 Support for PDF & PPT ingestion  
- ☁️ Cloud deployment (OpenAI / Pinecone integration)  
- 👥 Multi-user system with authentication  
- 💬 Chat history & session memory  

---

## 🤝 Contact

- **GitHub**: [maxtro64](https://github.com/maxtro64)  
- **LinkedIn**: [Shivam Yadav](https://www.linkedin.com/in/shivam-yadav-b87300294/)  

---

## ⭐ Support

If you found this project useful, consider giving it a ⭐ on GitHub!

---

💡 *Built with a focus on real-world AI applications and practical learning.*