import streamlit as st
import os
import torch
from transformers import (
    AutoTokenizer, AutoModelForCausalLM,
    BlipProcessor, BlipForConditionalGeneration,
    BitsAndBytesConfig, pipeline
)
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from langchain_community.document_loaders import PyPDFLoader, CSVLoader, ArxivLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from gtts import gTTS
import whisper
import tempfile
from audio_recorder_streamlit import audio_recorder
from PIL import Image

# --- CONFIGURATION ---
# SET YOUR HUGGINGFACE TOKEN HERE
os.environ["HF_TOKEN"] = "YOUR_HF_TOKEN_HERE"  

# Page Config
st.set_page_config(page_title="Multimodal AI Chatbot", layout="wide")
st.title("🤖 Multimodal RAG Chatbot (PDF, CSV, Arxiv, Vision & Audio)")

# --- CACHED RESOURCE LOADING ---
@st.cache_resource
def load_llm():
    """Loads a 4-bit quantized LLM to fit in T4 GPU."""
    model_id = "mistralai/Mistral-7B-Instruct-v0.2" # Solid instruction tuned model
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id, token=os.environ["HF_TOKEN"])
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        token=os.environ["HF_TOKEN"]
    )

    pipe = pipeline(
        "text-generation", 
        model=model, 
        tokenizer=tokenizer, 
        max_new_tokens=512,
        temperature=0.1,
        repetition_penalty=1.1
    )
    return HuggingFacePipeline(pipeline=pipe)

@st.cache_resource
def load_vision_model():
    """Loads BLIP for Image Captioning."""
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base").to("cuda")
    return processor, model

@st.cache_resource
def load_whisper():
    """Loads Whisper for Audio Transcription."""
    return whisper.load_model("base")

@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Initialize Models
try:
    llm = load_llm()
    vision_processor, vision_model = load_vision_model()
    stt_model = load_whisper()
    embedding_model = load_embeddings()
    st.success("Models loaded successfully!")
except Exception as e:
    st.error(f"Error loading models: {e}. Check your HF Token.")
    st.stop()

# --- BACKEND LOGIC ---

def process_file(uploaded_file):
    """Processes PDF, CSV or fetches Arxiv papers."""
    documents = []

    with tempfile.NamedTemporaryFile(delete=False) as tmp_file:
        tmp_file.write(uploaded_file.getvalue())
        tmp_path = tmp_file.name

    if uploaded_file.name.endswith('.pdf'):
        loader = PyPDFLoader(tmp_path)
        documents.extend(loader.load())
    elif uploaded_file.name.endswith('.csv'):
        loader = CSVLoader(tmp_path)
        documents.extend(loader.load())

    return documents

def process_arxiv(query):
    """Fetches papers from Arxiv."""
    loader = ArxivLoader(query=query, load_max_docs=1)
    return loader.load()

def generate_image_caption(image):
    """Generates a caption for the uploaded image."""
    inputs = vision_processor(image, return_tensors="pt").to("cuda")
    out = vision_model.generate(**inputs)
    caption = vision_processor.decode(out[0], skip_special_tokens=True)
    return caption

def transcribe_audio(audio_bytes):
    """Transcribes audio using Whisper."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp_audio:
        tmp_audio.write(audio_bytes)
        tmp_path = tmp_audio.name

    result = stt_model.transcribe(tmp_path)
    return result["text"]

def text_to_speech(text):
    """Converts text to speech using gTTS."""
    tts = gTTS(text=text, lang='en')
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp3") as tmp_mp3:
        tts.save(tmp_mp3.name)
        return tmp_mp3.name

# --- SESSION STATE ---
if "vectors" not in st.session_state:
    st.session_state.vectors = None
if "conversation" not in st.session_state:
    st.session_state.conversation = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "image_context" not in st.session_state:
    st.session_state.image_context = ""

# --- SIDEBAR (INPUTS) ---
with st.sidebar:
    st.header("1. Document Upload (RAG)")
    uploaded_file = st.file_uploader("Upload PDF or CSV", type=["pdf", "csv"])
    arxiv_id = st.text_input("Or enter Arxiv Query (e.g., 'Attention is all you need')")

    if st.button("Process Documents"):
        with st.spinner("Processing..."):
            docs = []
            if uploaded_file:
                docs.extend(process_file(uploaded_file))
            if arxiv_id:
                docs.extend(process_arxiv(arxiv_id))

            if docs:
                text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
                splits = text_splitter.split_documents(docs)
                st.session_state.vectors = Chroma.from_documents(splits, embedding_model)

                # Create Memory Chain
                memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
                st.session_state.conversation = ConversationalRetrievalChain.from_llm(
                    llm=llm,
                    retriever=st.session_state.vectors.as_retriever(),
                    memory=memory
                )
                st.success("Knowledge Base Updated!")
            else:
                st.warning("No valid documents found.")

    st.divider()

    st.header("2. Image Upload (Multimodal)")
    uploaded_image = st.file_uploader("Upload an Image", type=["jpg", "jpeg", "png"])
    if uploaded_image:
        image = Image.open(uploaded_image).convert('RGB')
        st.image(image, caption="Uploaded Image", use_column_width=True)
        if st.button("Analyze Image"):
            caption = generate_image_caption(image)
            st.session_state.image_context = f" I am currently looking at an image that shows: {caption}."
            st.success(f"Image processed: {caption}")

# --- MAIN CHAT INTERFACE ---

# Audio Input (Bonus)
st.write("### 🎤 Audio Input")
audio_bytes = audio_recorder(pause_threshold=2.0)
if audio_bytes:
    st.audio(audio_bytes, format="audio/wav")
    transcribed_text = transcribe_audio(audio_bytes)
    st.info(f"Transcribed: {transcribed_text}")
    user_input = transcribed_text
else:
    user_input = st.chat_input("Ask a question about your documents or image...")

# Chat Logic
if user_input:
    # 1. Handle Visual Context
    final_prompt = user_input
    if st.session_state.image_context:
        final_prompt = f"[Context: {st.session_state.image_context}] User Question: {user_input}"

    # 2. Get Response
    if st.session_state.conversation:
        response = st.session_state.conversation({"question": final_prompt})
        answer = response['answer']
    else:
        # Fallback if no docs uploaded yet
        answer = llm.invoke(final_prompt)

    # 3. Update History
    st.session_state.chat_history.append(("You", user_input))
    st.session_state.chat_history.append(("Bot", answer))

    # 4. Audio Output (Bonus)
    audio_file = text_to_speech(answer)
    st.audio(audio_file, format='audio/mp3', start_time=0)

# Display Conversation
st.write("### 💬 Conversation History")
for role, text in st.session_state.chat_history:
    if role == "You":
        st.chat_message("user").write(text)
    else:
        st.chat_message("assistant").write(text)
