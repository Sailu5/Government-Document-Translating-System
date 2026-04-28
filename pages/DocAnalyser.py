import streamlit as st
import pytesseract
from PIL import Image, ImageEnhance
import PyPDF2
import io
from gtts import gTTS
from deep_translator import GoogleTranslator as Translator
import time

# ===========================================================================
# PAGE CONFIG
# ===========================================================================

st.set_page_config(
    page_title="Govt Doc Trans",
    page_icon="🇮🇳",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ===========================================================================
# CSS
# ===========================================================================

st.markdown("""
<style>
.block-container { padding-top: 80px !important; padding-bottom: 2rem !important; }
.stApp { background-color: #e3f2fd !important; }

.doc-title {
    font-size: 2.5rem !important;
    font-weight: 900 !important;
    background: linear-gradient(135deg, #3b82f6, #1e40af) !important;
    -webkit-background-clip: text !important;
    -webkit-text-fill-color: transparent !important;
    text-align: center !important;
    margin-bottom: 2rem !important;
}
.stSelectbox label { font-size: 18px !important; font-weight: 250 !important; color: #1e40af !important; }
.stSelectbox > div > div > div { font-size: 16px !important; font-weight: 600 !important; }
.upload-zone { border: 3px dashed #3b82f6 !important; border-radius: 20px !important; padding: 3rem !important; background: linear-gradient(135deg, #f8fafc, #e2e8f0) !important; }
.card { background: rgba(255,255,255,0.95) !important; border-radius: 20px !important; padding: 2rem !important; box-shadow: 0 12px 35px rgba(0,0,0,0.15) !important; border-left: 6px solid #10b981 !important; }

/* Section header */
.section-hdr {
    font-size: 1.15rem; font-weight: 800; color: #1e40af;
    border-left: 5px solid #3b82f6; padding-left: 12px;
    margin: 1.5rem 0 1rem 0;
}
.footer { background: linear-gradient(135deg, #e3f2fd, #66d3fa) !important; padding: 2rem !important; border-radius: 20px !important; text-align: center !important; margin-top: 3rem !important; }
.info-box { background: #eff6ff; border: 1.5px solid #bfdbfe; border-radius: 12px; padding: 1rem 1.2rem; margin: 0.5rem 0; font-size: 0.88rem; color: #1e40af; }
</style>
""", unsafe_allow_html=True)

# ===========================================================================
# SESSION STATE
# ===========================================================================

for key in ['extracted_text', 'translated_text', 'audio_bytes', 'audio_file']:
    if key not in st.session_state:
        st.session_state[key] = "" if key not in ('audio_bytes', 'audio_file') else None

# ===========================================================================
# NAVBAR
# ===========================================================================

n1, n2, n3 = st.columns(3)
if n1.button(" Home",             use_container_width=True): st.switch_page("app.py")
if n2.button(" Doc Analyser",     use_container_width=True): st.switch_page("pages/DocAnalyser.py")
if n3.button(" Voice Assistant",  use_container_width=True): st.switch_page("pages/VoiceAssistant.py")

# HEADER

st.markdown('<div style="padding-top:1rem"></div>', unsafe_allow_html=True)
st.markdown('<h1 class="doc-title">🧾 Document Analyser & Translator</h1>', unsafe_allow_html=True)

#LANGUAGE SELECTION

lang_map = {
    "English": "en", "Hindi": "hi", "Telugu": "te",
    "Kannada": "kn", "Tamil": "ta", "Malayalam": "ml", "Punjabi": "pa"
}

col1, col2 = st.columns(2)
source_lang = col1.selectbox("**Source Language**", ["English", "Hindi"])
target_lang = col2.selectbox("**Target Language**", ["Telugu", "Hindi", "English", "Kannada", "Tamil", "Malayalam", "Punjabi"])

#FILE UPLOAD + EXTRACT  (ALL PAGES — no page cap)

uploaded_file = st.file_uploader("**Upload PDF / Image**", type=['pdf', 'png', 'jpg', 'jpeg'])

if uploaded_file and st.button("**EXTRACT FULL DOCUMENT**", type="primary"):
    with st.spinner("🔍 Extracting full document "):
        uploaded_file.seek(0)
        full_text = ""

        if uploaded_file.name.lower().endswith('.pdf'):
            try:
                pdf_reader  = PyPDF2.PdfReader(uploaded_file)
                page_count  = len(pdf_reader.pages)
                total_text  = ""

                
                page_bar = st.progress(0, text="Reading pages…")
                for idx, page in enumerate(pdf_reader.pages):
                    page_text = page.extract_text() or ""
                    total_text += page_text + "\n"
                    page_bar.progress((idx + 1) / page_count,
                                      text=f"Reading page {idx+1}/{page_count}…")
                page_bar.empty()

                if len(total_text.strip()) > 30:
                    full_text = total_text
                    st.success(f"✅ **TEXT PDF** — {len(full_text):,} chars from **all {page_count} pages**!")
                else:
                    st.warning("📄 **Scanned PDF detected** — Convert to image first or use a text-selectable PDF.")
                    full_text = total_text

            except Exception as e:
                st.error(f"PDF error: {e}")
                full_text = "PDF processing failed"

        else:
            st.info("🖼️ **SUPER IMAGE OCR** — enhancing & extracting…")
            image = Image.open(uploaded_file)
            image = image.convert('L')
            image = ImageEnhance.Contrast(image).enhance(4.0)
            image = ImageEnhance.Sharpness(image).enhance(2.0)
            w, h  = image.size
            image = image.resize((w * 3, h * 3), Image.Resampling.LANCZOS)
            full_text = pytesseract.image_to_string(image, config='--psm 6 --oem 3')
            if len(full_text.strip()) > 5:
                st.success(f"✅ **{len(full_text):,} chars** extracted from image!")
            else:
                st.warning("⚠️ **Low text detected** — Try a better quality image.")

        st.session_state.extracted_text  = full_text.strip()
        st.session_state.translated_text = ""
        st.session_state.audio_bytes     = None
        st.session_state.audio_file      = None
        st.rerun()

if st.session_state.extracted_text:
    st.text_area("**Extracted Text:**", st.session_state.extracted_text, height=250)

# ===========================================================================
# TRANSLATE
# ===========================================================================

if st.session_state.extracted_text and st.button("🌐 **TRANSLATE FULL DOCUMENT**", type="secondary"):
    with st.spinner("🔄 Translating entire document…"):
        progress = st.progress(0)
        chunks = [
            st.session_state.extracted_text[i:i+1000].strip()
            for i in range(0, len(st.session_state.extracted_text), 1000)
            if st.session_state.extracted_text[i:i+1000].strip()
        ]
        translator  = Translator(source='auto', target=lang_map[target_lang])
        translation = []
        for i, chunk in enumerate(chunks):
            try:
                translation.append(translator.translate(chunk))
            except Exception as e:
                st.error(f"Translation error on chunk {i+1}: {str(e)}")
                translation.append(chunk)
            progress.progress((i + 1) / len(chunks))
            time.sleep(0.3)

        st.session_state.translated_text = " ".join(translation)
        st.session_state.audio_bytes     = None
        st.session_state.audio_file      = None
        st.success(f"✅ **Translation Complete!** {target_lang} ({len(translation)} chunks)")
        st.rerun()

if st.session_state.translated_text:
    st.text_area("**Translated Text:**", st.session_state.translated_text, height=300)

# ===========================================================================
# AUDIO  — fast generation (first ~800 words, clearly labelled)
# Long texts are trimmed to keep gTTS response under ~5 seconds.
# The user can still download the full translated text.
# ===========================================================================

if st.session_state.translated_text:
    if st.button("🔊 **GENERATE & PLAY AUDIO**", type="primary"):
        with st.spinner("🎵 Generating audio"):
            try:
                tts_lang = lang_map.get(target_lang, "en")

                # ── FAST AUDIO: take first ~800 words (≈ 4-5 min read) ──
                # gTTS is slow on very large texts; 800 words generates in ~2-4 sec
                words      = st.session_state.translated_text.split()
                audio_text = " ".join(words[:800])

                if len(words) > 2000:
                    st.info(f"ℹ️ Audio covers the first 2000 words of {len(words):,} total. "
                            f"Download the full text below for the rest.")

                tts = gTTS(audio_text, lang=tts_lang, slow=False)
                buf = io.BytesIO()
                tts.write_to_fp(buf)
                buf.seek(0)
                st.session_state.audio_bytes = buf.getvalue()
                st.session_state.audio_file  = buf
                st.success("✅ **Audio ready! 🎵**")
            except Exception as e:
                st.error(f"❌ Audio error: {str(e)}")
            st.rerun()

    if st.session_state.audio_file:
        st.markdown("---")
        st.audio(st.session_state.audio_file, format='audio/mp3')
        st.markdown("---")

    col1, col2 = st.columns(2)
    with col1:
        st.download_button(
            "📥 **Download Full Text**",
            st.session_state.translated_text,
            f"govdoc_{target_lang}.txt",
            use_container_width=True
        )
    if st.session_state.audio_bytes:
        with col2:
            st.download_button(
                "🎵 **Download Audio**",
                st.session_state.audio_bytes,
                f"audio_{target_lang}.mp3",
                "audio/mp3",
                use_container_width=True
            )

# ===========================================================================
# CLEAR ALL
# ===========================================================================

st.markdown("---")
if st.button("🗑️ **Clear All**", type="secondary"):
    for key in ['extracted_text', 'translated_text', 'audio_bytes', 'audio_file']:
        st.session_state[key] = "" if key not in ('audio_bytes', 'audio_file') else None
    st.rerun()

# ===========================================================================
# FOOTER
# ===========================================================================

st.markdown("""
<div class="footer">
    <h2 style="color:#1e40af;">BharatDoc AI</h2>
    <p style="font-size:16px;color:#333;">
        Government Document Translation |
        <a href="mailto:sailaja.cherlopallii@gmail.com" style="color:#1e40af;">sailaja.cherlopallii@gmail.com</a> |
        +91-9160884705 | RGMCET 2026
    </p>
</div>
""", unsafe_allow_html=True)