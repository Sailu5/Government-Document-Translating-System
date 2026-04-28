import streamlit as st
import pytesseract
from PIL import Image, ImageEnhance
# from langchain_community.document_loaders import PyPDFLoader
import io
# from gtts import gTTS
# from deep_translator import GoogleTranslator
import time
import os
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_ollama import OllamaEmbeddings, ChatOllama
# from langchain_community.vectorstores import Chroma
# from langchain_core.prompts import PromptTemplate
from faster_whisper import WhisperModel
import pyaudio
import numpy as np

# Language mappings
LANGUAGES = {
    'en': 'English',
    'hi': 'Hindi (हिंदी)',
    'ta': 'Tamil (தமிழ்)', 
    'te': 'Telugu (తెలుగు)',
    'kn': 'Kannada (ಕನ್ನಡ)',
    'ml': 'Malayalam (മലയാളം)',
    'mr': 'Marathi (मराठी)',
    'gu': 'Gujarati (ગુજરાતી)',
    'bn': 'Bengali (বাংলা)',
    'pa': 'Punjabi (ਪੰਜਾਬੀ)',
    'or': 'Odia (ଓଡ଼ିଆ)',
    'as': 'Assamese (অসমীয়া)'
}

# Paths for RAG
DOCS_FOLDER = "documents/"
DB_PATH = "chroma_db_new/"

# ===== CONFIG + INDIA FLAG =====
st.set_page_config(
    page_title="Govt Doc Trans", 
    page_icon="🇮🇳",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Session state - ENHANCED with tab control
if 'page' not in st.session_state:
    st.session_state.page = "Home"
if 'active_tab' not in st.session_state:
    st.session_state.active_tab = 0  # 0=Doc Processing, 1=Text QA, 2=Voice QA
if 'extracted_text' not in st.session_state:
    st.session_state.extracted_text = ""
if 'translated_text' not in st.session_state:
    st.session_state.translated_text = ""
if 'db_ready' not in st.session_state: 
    st.session_state.db_ready = False
if 'chat_history' not in st.session_state: 
    st.session_state.chat_history = []
if 'temp_audio' not in st.session_state: 
    st.session_state.temp_audio = None
if 'answers' not in st.session_state:
    st.session_state.answers = []


# ===== COMPLETE CSS - FIXED NAVBAR + FOOTER + SCROLLABLE BODY =====
st.markdown("""
<style>
/* ===== RESET STREAMLIT DEFAULTS ===== */
[data-testid="stHeader"] {display: none !important;}
[data-testid="stToolbar"] {display: none !important;}

/* ===== FIXED NAVBAR - STAYS AT TOP ===== */
#navbar-main {
    position: fixed !important;
    top: 0 !important;
    left: 0 !important;
    right: 0 !important;
    z-index: 9999 !important;
    background: linear-gradient(115deg, #66d3fa, #e3f2fd ) !important;
    height: 60px !important;
    box-shadow: 0 2px 10px rgba(0,0,0,0.15) !important;
    padding: 0 !important;
}

/* ===== FULLY SCROLLABLE BODY - NO CONTENT HIDDEN ===== */
.block-container {
    padding-top: 90px !important;
    padding-bottom: 280px !important;
    max-height: none !important;
    overflow-y: auto !important;
    padding-top: 80px !important;  
    padding-bottom: 2rem !important;  
}

.stApp {
    background-color: #e3f2fd !important;
}

/* NORMAL FOOTER - SCROLLS WITH CONTENT */
.footer-normal {
    background: linear-gradient(135deg, #e3f2fd, #66d3fa) !important;
    padding: 2rem !important;
    border-radius: 20px !important;
    # margin: 3rem 0 2rem 0 !important;
    text-align: center !important;
    bottom: 0 !important;
    left: 0 !important;
    right: 0 !important;
}


/* ===== NAVBAR BUTTONS ===== */
.navbar-btn {
    height: 50px !important;
    border-radius: 12px !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    background: rgba(255,255,255,0.15) !important;
    color: black !important;
    font-weight: 700 !important;
    font-size: 16px !important;
    transition: all 0.3s ease !important;
    width: 100% !important;
    margin: 5px 3px !important;
}

.navbar-btn:hover {
    background: #e3f2fd !important;
    color: #1e3a8a !important;
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 20px rgba(255,255,255,0.4) !important;
}

/* ===== NAVBAR LOGO ===== */
.navbar-logo {
    font-size: 22px !important;
            text-align: center !important;
    font-weight: 900 !important;
    color: black !important;
    padding: 10px 18px !important;
    background: #66d3fa !important;
    border-radius: 5px !important;
    margin: 3px 0 !important;
    display: flex !important;
    align-items: center !important;
}

/* ===== CARDS ===== */
.card {
    background: rgba(255,255,255,0.95) !important;
    border-radius: 20px !important;
    padding: 2rem !important;
    margin: 1rem 0 !important;
    box-shadow: 0 12px 35px rgba(0,0,0,0.15) !important;
    border-left: 6px solid #3b82f6 !important;
}

/* ===== ACTIVE TAB INDICATOR ===== */
.stTabs [data-baseweb="tab-list"] {
    background: linear-gradient(135deg, #1e40af, #3b82f6) !important;
    border-radius: 15px !important;
    padding: 8px !important;
}

.stTabs [data-baseweb="tab"] {
    border-radius: 10px !important;
    font-weight: 700 !important;
}

/* HERO SECTION - LIGHT BACKGROUND */
.hero-section {
    background: linear-gradient(135deg, #f0f9ff 0%, #e3f2fd 50%, #d1e8ff 100%) !important;
    padding: 4rem 2rem !important;
    color: #1e293b !important;
    text-align: center !important;
    border-radius: 25px !important;
    margin: 1rem 0 !important;
    box-shadow: 0 10px 30px rgba(102,211,250,0.2) !important;
    border: 1px solid rgba(255,255,255,0.8) !important;
}

.hero-title {
    font-size: 3rem !important;
    font-weight: 900 !important;
    margin-bottom: 1rem !important;
    background: linear-gradient(135deg, #1e40af, #3b82f6) !important;
    -webkit-background-clip: text !important;
    -webkit-text-fill-color: transparent !important;
    background-clip: text !important;
}
/* DOC ANALYZER SPECIFIC */
.doc-card {border-left: 6px solid #10b981 !important;}
.upload-zone {
    border: 3px dashed #3b82f6 !important;
    border-radius: 15px !important;
    padding: 2rem !important;
    text-align: center !important;
    background: linear-gradient(135deg, #f8fafc, #e2e8f0);
}

            




</style>
""", unsafe_allow_html=True)

# ===== FIXED NAVBAR FUNCTION =====
# ===== FIXED NAVBAR THAT ACTUALLY WORKS =====
def render_navbar():
    st.markdown("""
    <div id="navbar-main">
        <div style="display: flex; align-items: center; height: 60px; margin: 0 auto;">
            <div style="flex: 1;">
                <div class="navbar-logo">BharatDoc AI</div>
            </div>
                 

    </div>
    """, unsafe_allow_html=True)
    

render_navbar()# Custom navigation buttons (replace your HTML buttons)
col1, col2, col3 = st.columns(3)

if col1.button(" Home", use_container_width=True):
    st.switch_page("app.py")
if col2.button(" Doc Analyser", use_container_width=True):
    st.switch_page("pages/DocAnalyser.py")

if col3.button(" Voice Assistant", use_container_width=True):
    st.switch_page("pages/VoiceAssistant.py")


# ===== URL + HASH NAVIGATION (AFTER NAVBAR) =====
query_params = st.query_params
hash_page = st.query_params.get("page", "Home")[0] if st.query_params.get("page") else "Home"

# Update session state from URL
if hash_page:
    st.session_state.page = hash_page



# HOME PAGE - HERO + ABOUT
if st.session_state.page == "Home":
    # HERO SECTION
    st.markdown("""
    <div class="hero-section">
        <h1 class="hero-title">AI-Powered Government Document Translation System</h1>
        <h2 style="font-size: 1.8rem; font-weight: 700; margin-bottom: 1.5rem; color: #1e40af;">
            Breaking Language Barriers for Digital Governance
        </h2>
        <p style="font-size: 1.2rem; max-width: 800px; margin: 0 auto 2rem; line-height: 1.7; color: #475569;">
            BharatDoc AI is an intelligent platform that translates government documents into regional languages, 
            enabling every citizen to understand policies, schemes, and official notifications easily.
        </p>
        <p style="font-size: 1.1rem; max-width: 700px; margin: 0 auto 2.5rem; line-height: 1.6; color: #64748b;">
            Using Artificial Intelligence and Natural Language Processing, the system provides document translation, 
            interactive text-based assistance, and voice-based interaction to support inclusive digital access across India.
        </p>
        <div style="font-size: 1.3rem; color: #059669; font-weight: 700; background: rgba(5,150,105,0.1); padding: 1rem 2rem; border-radius: 15px; border-left: 5px solid #059669; display: inline-block; margin-bottom: 2rem;">
            👉 Empowering citizens through language accessibility.
        </div>
        <button style="background: linear-gradient(135deg, #3b82f6, #1e40af); color: white; padding: 16px 45px; border: none; border-radius: 50px; font-size: 18px; font-weight: 700; cursor: pointer; box-shadow: 0 10px 25px rgba(59,130,246,0.4);" onclick="window.location.href='?page=DocAnalyzer'">
            🚀 Start Processing Documents
        </button>
    </div>
    """, unsafe_allow_html=True)
    




# ===== ENHANCED FIXED FOOTER WITH FULL CONTACT DETAILS =====
def render_footer():
    st.markdown("""
    <div class="footer-normal">
        <h2 style="color: #1e40af; margin-bottom: 1rem;">BharatDoc AI</h2>
        <p style="font-size: 16px; color: #333;">
            Government Document Translation | 
            <a href="mailto:sailaja.cherlopallii@gmail.com" style="color: #1e40af;">sailaja.cherlopallii@gmail.com</a> | 
            +91-9160884705 | RGMCET 2026
        </p>
    </div>
    """, unsafe_allow_html=True)
render_footer()



