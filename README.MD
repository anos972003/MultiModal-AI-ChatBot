# 🤖 Multimodal AI Chatbot

A powerful, all-in-one RAG (Retrieval-Augmented Generation) chatbot capable of processing **Text**, **Images**, and **Audio**. 

Built with **Streamlit**, this application integrates **Mistral-7B** for reasoning, **BLIP** for vision, and **Whisper** for audio transcription, allowing users to chat with their PDFs, CSVs, or Arxiv papers using voice or text.

## ✨ Features

* **📚 RAG (Document Q&A):** Upload PDF or CSV files, or query Arxiv papers directly to chat with them.
* **👁️ Computer Vision:** Upload images; the bot "sees" them (using BLIP) and adds the visual context to the conversation.
* **🎙️ Voice Interaction:** Speak to the bot using **Whisper** (speech-to-text) and hear the response via **gTTS** (text-to-speech).
* **⚡ Efficient & Local:** Runs on a GPU (optimized for T4) using 4-bit quantization via `bitsandbytes`.
* **🧠 Advanced Memory:** Maintains conversation history for context-aware replies.

## 🛠️ Tech Stack

* **Frontend:** Streamlit
* **LLM:** Mistral-7B-Instruct-v0.2 (Quantized)
* **Vision:** Salesforce BLIP
* **Audio:** OpenAI Whisper & gTTS
* **Orchestration:** LangChain
* **Vector DB:** ChromaDB

## 🚀 Installation

### 1. Clone the Repository
```bash
git clone [https://github.com/yourusername/multimodal-chatbot.git](https://github.com/yourusername/multimodal-chatbot.git)
cd multimodal-chatbot

---

## Install Dependencies

```bash
pip install -r requirements.txt
