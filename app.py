"""Small web UI.   streamlit run app.py"""
import tempfile
import time
from pathlib import Path

import streamlit as st

from egyptian_stt_tts import config

ROOT = Path(__file__).resolve().parent
EXAMPLE_AUDIO = ROOT / "examples" / "arabic-egyptian.mp3"
EXAMPLE_SENTENCES = [s for s in (ROOT / "examples" / "sentences.txt").read_text(encoding="utf-8").splitlines() if s.strip()]

st.set_page_config(page_title="Egyptian Arabic speech tools", page_icon="🎙️", layout="centered")
st.title("🎙️ Egyptian Arabic: speech ⇄ text")
st.caption("Audio → text with Cohere Transcribe 2.0 · text → speech with Trelis/egyptian-arabic-tts-research")


@st.cache_resource(show_spinner="Loading the speech-to-text model (the first run downloads about 4 GB) ...")
def load_stt():
    config.ensure_models(tts=False)
    from egyptian_stt_tts import SpeechToText
    return SpeechToText()


@st.cache_resource(show_spinner="Loading the text-to-speech model (the first run downloads about 9.5 GB) ...")
def load_tts(steps: int):
    config.ensure_models(stt=False)
    from egyptian_stt_tts import TextToSpeech
    return TextToSpeech(steps=steps)


with st.sidebar:
    st.subheader("Device")
    st.write(config.describe_device())
    st.subheader("Models")
    st.markdown(f"- speech to text: `{config.STT_REPO}` (Apache-2.0)\n- text to speech: `{config.TTS_REPO}` (**CC BY-NC 4.0, non-commercial**)")
    steps = st.slider("Speech quality / speed", 4, 16, 10, help="Fewer steps = faster and a little rougher. On a CPU try 6.")
    st.caption("Generated speech is AI-generated. Please say so when you share it.")

tab_stt, tab_tts = st.tabs(["Audio → text", "Text → speech"])

with tab_stt:
    source = st.radio("Audio", ["Example recording", "Upload a file"], horizontal=True)
    audio_path, audio_name = None, None
    if source == "Example recording":
        audio_path, audio_name = EXAMPLE_AUDIO, EXAMPLE_AUDIO.stem
        st.audio(str(audio_path))
    else:
        up = st.file_uploader("mp3, wav, m4a, flac, ogg", type=["mp3", "wav", "m4a", "flac", "ogg", "opus", "aac"])
        if up is not None:
            tmp = Path(tempfile.mkdtemp()) / up.name; tmp.write_bytes(up.getvalue())
            audio_path, audio_name = tmp, Path(up.name).stem
            st.audio(up.getvalue())
    c1, c2 = st.columns(2)
    language = c1.selectbox("Language", ["ar", "en", "auto"], help="'auto' detects the language")
    mode = c2.selectbox("Transcript style", ["verbatim", "clean"], help="verbatim keeps fillers and repeats; clean removes them")
    if st.button("Transcribe", type="primary", disabled=audio_path is None):
        stt = load_stt()
        with st.spinner("Transcribing ..."):
            tr = stt(audio_path, language, mode)
        st.session_state["transcript"] = (tr, audio_name)
    if "transcript" in st.session_state:
        tr, name = st.session_state["transcript"]
        st.success(f"{tr.audio_seconds:.0f} s of audio transcribed in {tr.seconds:.1f} s")
        st.text_area("Text", tr.text, height=160, key="stt_text")
        with st.expander("Timed lines"):
            st.code("\n".join(tr.timed_lines()), language=None)
        st.download_button("Download timed transcript (.txt)", "\n".join(tr.timed_lines()), file_name=f"{name}.txt")
        if st.button("Send this text to the Text → speech tab"):
            st.session_state["tts_text"] = tr.text
            st.info("Done. Open the 'Text → speech' tab.")

with tab_tts:
    pick = st.selectbox("Example sentences", ["(write your own)"] + EXAMPLE_SENTENCES)
    default = st.session_state.get("tts_text", "")
    if pick != "(write your own)":
        default = pick
    text = st.text_area("Egyptian Arabic text", default, height=140, placeholder="اكتب هنا...", key=f"tts_box_{hash(default)}")
    if st.button("Speak", type="primary", disabled=not text.strip()):
        tts = load_tts(steps)
        bar = st.progress(0.0, text="Speaking ...")
        t0 = time.time()
        wav, sr = tts(text, progress=lambda i, n: bar.progress(i / n, text=f"Speaking piece {i}/{n} ..."))
        bar.empty()
        import io
        import soundfile as sf
        buf = io.BytesIO(); sf.write(buf, wav, sr, format="WAV")
        st.session_state["speech"] = (buf.getvalue(), len(wav) / sr, time.time() - t0)
    if "speech" in st.session_state:
        data, dur, took = st.session_state["speech"]
        st.success(f"{dur:.1f} s of speech generated in {took:.1f} s")
        st.audio(data, format="audio/wav")
        st.download_button("Download .wav", data, file_name="speech.wav", mime="audio/wav")
