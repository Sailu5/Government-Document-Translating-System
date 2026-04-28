import streamlit as st
import io
import os
import tempfile
from gtts import gTTS
from deep_translator import GoogleTranslator

# ── Optional packages ───────────────────────────────────────────────────────
SR_OK = False
try:
    import speech_recognition as sr
    SR_OK = True
except ImportError:
    pass

PYDUB_OK = False
try:
    from pydub import AudioSegment
    PYDUB_OK = True
except ImportError:
    pass

# ===========================================================================
# PAGE CONFIG
# ===========================================================================

st.set_page_config(
    page_title="Voice Assistant — BharatDoc AI",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ===========================================================================
# CSS
# ===========================================================================

st.markdown("""
<style>
[data-testid="stHeader"]  { display:none !important; }
[data-testid="stToolbar"] { display:none !important; }
.stApp { background-color:#f0f7ff !important; }
.block-container { padding-top:16px !important; padding-bottom:2rem !important; }

.page-title {
    font-size:2.2rem; font-weight:900;
    background: linear-gradient(135deg,#7c3aed,#dc2626);
    -webkit-background-clip:text; -webkit-text-fill-color:transparent;
    text-align:center; margin-bottom:0.2rem;
}

.chat-q {
    background:linear-gradient(135deg,#fef3c7,#fde68a);
    border-radius:16px 16px 4px 16px; padding:12px 18px; margin:6px 0;
    border-left:4px solid #f59e0b; font-weight:600;
}
.chat-a {
    background:linear-gradient(135deg,#f5f3ff,#ede9fe);
    border-radius:16px 16px 16px 4px; padding:14px 20px; margin:6px 0;
    border-left:4px solid #7c3aed; line-height:1.9; font-size:1rem;
}
.heard-box {
    background:#f0fdf4; border:2px solid #10b981; border-radius:12px;
    padding:12px 18px; margin:8px 0; font-size:1.05rem;
    font-weight:600; color:#166534;
}
.footer {
    background:linear-gradient(135deg,#e3f2fd,#66d3fa);
    padding:2rem; border-radius:20px; text-align:center; margin-top:3rem;
}
</style>
""", unsafe_allow_html=True)

# ===========================================================================
# NAVBAR
# ===========================================================================

n1, n2, n3 = st.columns(3)
if n1.button(" Home",            use_container_width=True): st.switch_page("app.py")
if n2.button(" Doc Analyser",    use_container_width=True): st.switch_page("pages/DocAnalyser.py")
if n3.button(" Voice Assistant", use_container_width=True): st.switch_page("pages/VoiceAssistant.py")

# ===========================================================================
# HEADER
# ===========================================================================

st.markdown('<div style="padding-top:1rem"></div>', unsafe_allow_html=True)
st.markdown('<h1 class="page-title">Voice Assistant</h1>', unsafe_allow_html=True)
st.markdown(
    "<p style='text-align:center;color:#475569;margin-bottom:1rem;'>"
    "Record your question — Instant answer in text — Audio on demand</p>",
    unsafe_allow_html=True
)

# ===========================================================================
# SESSION STATE
# ===========================================================================

for k, v in {"extracted_text": "", "va_chat": [], "pending_audio": {}}.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ===========================================================================
# LANGUAGE MAPS
# ===========================================================================

LANG_MAP = {
    "English":"en","Hindi":"hi","Telugu":"te","Kannada":"kn",
    "Tamil":"ta","Malayalam":"ml","Marathi":"mr","Bengali":"bn","Gujarati":"gu","Punjabi":"pa",
}
SR_LANG_MAP = {
    "English":"en-IN","Hindi":"hi-IN","Telugu":"te-IN","Kannada":"kn-IN",
    "Tamil":"ta-IN","Malayalam":"ml-IN","Marathi":"mr-IN","Bengali":"bn-IN",
    "Gujarati":"gu-IN","Punjabi":"pa-IN",
}

# ===========================================================================
# LANGUAGE SELECTORS
# ===========================================================================

lc1, lc2 = st.columns(2)
answer_lang = lc1.selectbox("Answer Language",        list(LANG_MAP.keys()), index=2)
speak_lang  = lc2.selectbox("Your Speaking Language", list(LANG_MAP.keys()), index=0)

doc_text = st.session_state.extracted_text.strip()

# ===========================================================================
# CORE FUNCTIONS
# ===========================================================================

def get_claude_client():
    try:
        import httpx
        import anthropic
        http = httpx.Client(
            timeout=httpx.Timeout(connect=10.0, read=45.0, write=10.0, pool=5.0),
            follow_redirects=True,
        )
        return anthropic.Anthropic(http_client=http)
    except Exception:
        try:
            import anthropic
            return anthropic.Anthropic()
        except Exception:
            return None


def do_transcribe(audio_bytes: bytes, speak_lang_name: str) -> tuple:
    if not SR_OK:
        return "", "Install: pip install SpeechRecognition pydub"

    wav_bytes = audio_bytes
    if PYDUB_OK:
        try:
            seg = (AudioSegment.from_file(io.BytesIO(audio_bytes))
                   .normalize()
                   .set_channels(1)
                   .set_frame_rate(16000)
                   .set_sample_width(2))
            buf = io.BytesIO()
            seg.export(buf, format="wav")
            wav_bytes = buf.getvalue()
        except Exception:
            pass

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(wav_bytes)
            tmp_path = tmp.name

        rec = sr.Recognizer()
        rec.energy_threshold      = 200
        rec.pause_threshold       = 1.4
        rec.phrase_threshold      = 0.2
        rec.non_speaking_duration = 0.8

        with sr.AudioFile(tmp_path) as source:
            rec.adjust_for_ambient_noise(source, duration=0.4)
            audio_data = rec.record(source)

        lang_code = SR_LANG_MAP.get(speak_lang_name, "en-IN")
        try:
            text = rec.recognize_google(audio_data, language=lang_code, show_all=False)
            return text.strip(), ""
        except Exception:
            text = rec.recognize_google(audio_data, language="en-IN")
            return text.strip(), ""

    except Exception as e:
        name = type(e).__name__
        if "UnknownValue" in name:
            return "", "Could not understand. Speak clearly in a quiet room."
        elif "RequestError" in name:
            return "", "Internet error. Check your connection."
        return "", f"Error: {e}"
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.unlink(tmp_path)


def do_answer(question: str, full_doc: str, ans_lang: str, ans_code: str) -> str:
    MAX_CHARS = 80000

    if len(full_doc) <= MAX_CHARS:
        context = full_doc
    else:
        q_words = set(w.lower() for w in question.split() if len(w) > 3)
        paras   = [p for p in full_doc.split('\n') if p.strip()]
        scored  = sorted(
            [(sum(1 for w in q_words if w in p.lower()), i, p) for i, p in enumerate(paras)],
            key=lambda x: -x[0]
        )
        top     = sorted(scored[:60], key=lambda x: x[1])
        context = (full_doc[:2000] + "\n[...]\n" +
                   "\n".join(p for _, _, p in top) +
                   "\n[...]\n" + full_doc[-500:])[:MAX_CHARS]

    client = get_claude_client()
    if client:
        try:
            prompt = (
                f"You are a concise document assistant for Indian government documents.\n\n"
                f"DOCUMENT:\n{context}\n\n"
                f"QUESTION: {question}\n\n"
                f"RULES:\n"
                f"1. Answer ONLY what is asked — no summaries.\n"
                f"2. Be specific: include names, dates, amounts from the document.\n"
                f"3. If not in document, say so briefly.\n"
                f"4. Respond entirely in {ans_lang}.\n"
                f"5. Keep answer under 200 words.\n\n"
                f"Answer in {ans_lang}:"
            )
            resp = client.messages.create(
                model="claude-sonnet-4-6",
                max_tokens=700,
                messages=[{"role": "user", "content": prompt}]
            )
            return resp.content[0].text.strip()

        except Exception as e:
            err = str(e)
            if "socket_options" in err or "httpx" in err.lower():
                return ("API error. Run: pip install httpx==0.27.0 then restart.\n\n"
                        "Keyword fallback:\n" + _keyword_answer(question, full_doc, ans_code))
    return _keyword_answer(question, full_doc, ans_code)


def _keyword_answer(question: str, full_doc: str, ans_code: str) -> str:
    sentences = full_doc.replace('\n', ' ').split('.')
    q_words   = set(w.lower() for w in question.split() if len(w) > 3)
    relevant  = [s.strip() for s in sentences
                 if any(w in s.lower() for w in q_words) and len(s.strip()) > 20]
    en_ans = (
        f"Based on the document ('{question}'): " + ". ".join(relevant[:4]) + "."
    ) if relevant else f"Information about '{question}' was not found in this document."
    if ans_code != "en":
        try:
            return GoogleTranslator(source="en", target=ans_code).translate(en_ans)
        except Exception:
            return en_ans
    return en_ans


def do_audio(text: str, lang_code: str):
    """Generate TTS audio and return bytes (not BytesIO) for safe session storage."""
    try:
        clean = text.replace("**","").replace("*","").replace("#","").replace("`","")
        tts = gTTS(clean[:3000], lang=lang_code, slow=False)
        buf = io.BytesIO()
        tts.write_to_fp(buf)
        return buf.getvalue()          # ← return raw bytes, safe to store in session state
    except Exception:
        return None


def show_qa(question, answer, lang):
    st.markdown(f'<div class="chat-q"><strong>You:</strong> {question}</div>',
                unsafe_allow_html=True)
    st.markdown(f'<div class="chat-a"><strong>Answer ({lang}):</strong><br><br>{answer}</div>',
                unsafe_allow_html=True)


def answer_and_show(question: str, key_prefix: str):
    ans_code = LANG_MAP[answer_lang]
    with st.spinner("Finding answer..."):
        answer = do_answer(question, doc_text, answer_lang, ans_code)

    # ── FIX: generate audio immediately and store in session state ──
    with st.spinner("Generating audio..."):
        audio_bytes = do_audio(answer, ans_code)

    entry_index = len(st.session_state.va_chat)
    st.session_state.va_chat.append({
        "question": question,
        "answer":   answer,
        "a_lang":   answer_lang,
        "ans_code": ans_code,
        "audio":    audio_bytes,       # ← stored as bytes in session state
    })

    show_qa(question, answer, answer_lang)

    # ── Play button reads from session state — survives reruns ──
    if audio_bytes:
        if st.button("▶ Play Audio Response", key=f"audio_{key_prefix}_{entry_index}"):
            st.audio(audio_bytes, format="audio/mp3")
    else:
        st.warning("Audio generation failed.")


# ===========================================================================
# STATUS CHECKS
# ===========================================================================

missing_pkgs = []
if not SR_OK:    missing_pkgs.append("SpeechRecognition")
if not PYDUB_OK: missing_pkgs.append("pydub")
if missing_pkgs:
    st.error(f"Missing packages: {', '.join(missing_pkgs)}")
    st.code(f"pip install {' '.join(missing_pkgs)}", language="bash")
    st.caption("Use Type Question tab meanwhile.")

_c = get_claude_client()
if not _c:
    st.warning("Claude API unavailable — keyword fallback active. "
               "Fix: pip install httpx==0.27.0 ; pip install anthropic --upgrade")

# ===========================================================================
# MAIN UI
# ===========================================================================

if doc_text:

    tab_voice, tab_type, tab_quick = st.tabs([
        "Voice Input",
        "Type Question",
        "Quick Questions",
    ])

    # ════════════════════════════════════════════════════════════════════════
    # TAB 1 — VOICE
    # ════════════════════════════════════════════════════════════════════════
    with tab_voice:
        audio_value = st.audio_input(
            "Click microphone, speak, then stop",
            key="mic_input"
        )

        if audio_value is not None:
            st.audio(audio_value, format="audio/wav")
            st.success("Audio captured — click Get Answer.")

            if st.button("Get Answer", type="primary",
                         use_container_width=True, key="voice_get_btn"):

                audio_bytes = audio_value.read()

                with st.spinner("Transcribing..."):
                    transcript, err = do_transcribe(audio_bytes, speak_lang)

                if err:
                    st.error(err)
                    st.info("Try speaking clearly or use the Type Question tab.")
                else:
                    st.markdown(
                        f'<div class="heard-box">You said: "{transcript}"</div>',
                        unsafe_allow_html=True
                    )
                    answer_and_show(transcript, f"voice_{len(st.session_state.va_chat)}")

        st.caption("Uses Google Free Speech Recognition — requires internet.")

    # ════════════════════════════════════════════════════════════════════════
    # TAB 2 — TYPE
    # ════════════════════════════════════════════════════════════════════════
    with tab_type:
        typed_q = st.text_area(
            "Type your question:",
            placeholder="e.g. What is the eligibility for this scheme?",
            height=110, key="typed_q_ta"
        )
        if st.button("Get Answer", type="primary",
                     use_container_width=True, key="typed_submit"):
            if typed_q.strip():
                answer_and_show(typed_q.strip(), f"type_{len(st.session_state.va_chat)}")
            else:
                st.warning("Please type a question first.")

    # ════════════════════════════════════════════════════════════════════════
    # TAB 3 — QUICK QUESTIONS
    # ════════════════════════════════════════════════════════════════════════
    with tab_quick:
        st.markdown("**Click any question for an instant answer:**")
        quick_list = [
            "What is the main purpose of this document?",
            "Who is eligible for this scheme?",
            "What are the key benefits mentioned?",
            "What documents are required to apply?",
            "What is the last date or deadline mentioned?",
            "How to apply for this scheme?",
            "What is the financial benefit or amount?",
            "What are the contact details mentioned?",
        ]
        qa, qb = st.columns(2)
        for idx, q in enumerate(quick_list):
            col = qa if idx % 2 == 0 else qb
            if col.button(q, key=f"qq_{idx}", use_container_width=True):
                answer_and_show(q, f"quick_{idx}_{len(st.session_state.va_chat)}")

    # ════════════════════════════════════════════════════════════════════════
    # CHAT HISTORY
    # ════════════════════════════════════════════════════════════════════════
    if st.session_state.va_chat:
        st.markdown("---")
        st.markdown("### Conversation History")
        for i, entry in enumerate(reversed(st.session_state.va_chat)):
            st.markdown(
                f'<div class="chat-q"><strong>You:</strong> {entry["question"]}</div>',
                unsafe_allow_html=True)
            st.markdown(
                f'<div class="chat-a"><strong>({entry["a_lang"]}):</strong><br><br>{entry["answer"]}</div>',
                unsafe_allow_html=True)

            # ── FIX: play audio directly from stored bytes ──
            if entry.get("audio"):
                if st.button("▶ Play", key=f"hist_audio_{i}", use_container_width=False):
                    st.audio(entry["audio"], format="audio/mp3")
            st.markdown("<hr style='margin:6px 0;border-color:#e2e8f0;'>",
                        unsafe_allow_html=True)

        if st.button("Clear Conversation", use_container_width=True):
            st.session_state.va_chat = []
            st.rerun()

# ===========================================================================
# NO DOCUMENT — redirect to Doc Analyser
# ===========================================================================

else:
    c1, c2, c3 = st.columns([1, 2, 1])
    with c2:
        st.markdown("""
        <div style="background:white;border-radius:20px;padding:2.5rem;
                    text-align:center;box-shadow:0 8px 25px rgba(0,0,0,0.08);margin-top:1.5rem;">
            <div style="font-size:3.5rem;margin-bottom:1rem;">📄</div>
            <h3 style="color:#1e40af;font-weight:800;">No Document Uploaded</h3>
            <p style="color:#475569;line-height:2.2;">
                <strong>Step 1:</strong> Go to <strong>Doc Analyser</strong><br>
                <strong>Step 2:</strong> Upload your PDF or image<br>
                <strong>Step 3:</strong> Click Extract Text<br>
                <strong>Step 4:</strong> Come back here and ask questions
            </p>
        </div>
        """, unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)
        if st.button("Go to Doc Analyser", type="primary", use_container_width=True):
            st.switch_page("pages/DocAnalyser.py")

# ===========================================================================
# FOOTER
# ===========================================================================

st.markdown("""
<div class="footer">
    <h3 style="color:#1e40af;margin-bottom:0.4rem;">BharatDoc AI</h3>
    <p style="color:#334155;">
        Government Document Translation &nbsp;|&nbsp;
        <a href="mailto:sailaja.cherlopallii@gmail.com" style="color:#1e40af;">
            sailaja.cherlopallii@gmail.com</a>
        &nbsp;|&nbsp; +91-9160884705 &nbsp;|&nbsp; RGMCET 2026
    </p>
</div>
""", unsafe_allow_html=True)