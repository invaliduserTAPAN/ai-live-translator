import gradio as gr
import numpy as np
import os
import tempfile
import time
import soundfile as sf
import threading
from faster_whisper import WhisperModel
from deep_translator import GoogleTranslator

# Suppress HF warnings
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'

# =========================================================
# SETTINGS
# =========================================================

MODEL_SIZE = "tiny"
DEVICE = "cpu"
COMPUTE_TYPE = "int8"

TARGET_SAMPLE_RATE = 16000

print("Loading Whisper model...")

whisper_model = WhisperModel(
    MODEL_SIZE,
    device=DEVICE,
    compute_type=COMPUTE_TYPE
)

print("Whisper loaded!")

# =========================================================
# LANGUAGES
# =========================================================

LANGUAGES = {
    "English": "en",
    "Bengali": "bn",
    "Hindi": "hi",
    "Spanish": "es",
    "French": "fr",
    "German": "de",
    "Japanese": "ja",
    "Korean": "ko",
    "Chinese": "zh-CN",
    "Arabic": "ar",
    "Russian": "ru",
    "Portuguese": "pt",
    "Italian": "it",
}

# =========================================================
# GLOBAL STATE
# =========================================================

subtitle_history = []
original_history = []
current_target_lang = "bn"

# =========================================================
# AUDIO ENGINE
# =========================================================

class LiveTranscriber:

    def __init__(self):
        self.audio_buffer = np.array([], dtype=np.float32)
        self.lock = threading.Lock()

    def add_audio(self, audio):
        with self.lock:
            self.audio_buffer = np.concatenate([self.audio_buffer, audio])

            max_samples = TARGET_SAMPLE_RATE * 8
            if len(self.audio_buffer) > max_samples:
                self.audio_buffer = self.audio_buffer[-max_samples:]

    def get_chunk(self):
        with self.lock:
            if len(self.audio_buffer) < TARGET_SAMPLE_RATE * 2:
                return None

            chunk = self.audio_buffer.copy()
            self.audio_buffer = self.audio_buffer[-4000:]
            return chunk


live_engine = LiveTranscriber()

# =========================================================
# TRANSLATE
# =========================================================

def translate_text(text, target_lang):
    if not text:
        return ""

    if target_lang == "en":
        return text

    try:
        translator = GoogleTranslator(
            source="auto",
            target=target_lang
        )
        return translator.translate(text)

    except Exception as e:
        print("Translate error:", e)
        return text

# =========================================================
# BACKGROUND TRANSCRIBER
# =========================================================

def background_transcriber():
    global subtitle_history, original_history

    while True:
        try:
            chunk = live_engine.get_chunk()

            if chunk is None:
                time.sleep(0.3)
                continue

            temp_audio = tempfile.mktemp(suffix=".wav")

            sf.write(temp_audio, chunk, TARGET_SAMPLE_RATE)

            segments, _ = whisper_model.transcribe(
                temp_audio,
                beam_size=1,
                best_of=1,
                vad_filter=True,
                word_timestamps=False,
                condition_on_previous_text=False
            )

            text = " ".join(
                s.text.strip()
                for s in segments
                if s.text.strip()
            )

            if text:
                timestamp = time.strftime("%H:%M:%S")
                
                original_line = f"[{timestamp}] {text}"
                
                translated = translate_text(text, current_target_lang)
                translated_line = f"[{timestamp}] {translated}"

                if len(original_history) == 0 or original_history[-1] != original_line:
                    original_history.append(original_line)
                    subtitle_history.append(translated_line)

                original_history = original_history[-20:]
                subtitle_history = subtitle_history[-20:]

            try:
                os.unlink(temp_audio)
            except:
                pass

        except Exception as e:
            print("Background error:", e)
            time.sleep(1)

threading.Thread(
    target=background_transcriber,
    daemon=True
).start()

# =========================================================
# LIVE AUDIO STREAM
# =========================================================

def process_live_audio(audio_chunk, target_language):
    global current_target_lang

    current_target_lang = LANGUAGES.get(target_language, "bn")

    if audio_chunk is None:
        return "\n".join(original_history), "\n".join(subtitle_history)

    sample_rate, audio = audio_chunk

    if audio is None:
        return "\n".join(original_history), "\n".join(subtitle_history)

    try:
        audio = audio.astype(np.float32)

        if np.max(np.abs(audio)) > 1:
            audio = audio / 32768.0

        if audio.ndim > 1:
            audio = audio.mean(axis=1)

        if sample_rate != TARGET_SAMPLE_RATE:
            duration = len(audio) / sample_rate
            target_len = int(duration * TARGET_SAMPLE_RATE)

            audio = np.interp(
                np.linspace(0, len(audio), target_len),
                np.arange(len(audio)),
                audio
            )

        live_engine.add_audio(audio)

    except Exception as e:
        print("Audio process error:", e)

    return "\n".join(original_history), "\n".join(subtitle_history)

# =========================================================
# RESET
# =========================================================

def reset_live_state():
    global subtitle_history, original_history

    subtitle_history = []
    original_history = []
    live_engine.audio_buffer = np.array([], dtype=np.float32)

    return "🔄 Reset complete", "🔄 Reset complete"

# =========================================================
# UI - GRADIO 6.14.0 COMPATIBLE
# =========================================================

css = """
.main-header {
    text-align: center;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    padding: 2rem;
    border-radius: 15px;
    color: white;
    margin-bottom: 20px;
    box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
}

.main-header h1 {
    margin: 0;
    font-size: 2.5em;
    font-weight: 700;
}

.main-header p {
    margin: 0.5rem 0 0 0;
    font-size: 1.2em;
    opacity: 0.95;
}
"""

with gr.Blocks(title="AI Live Translator", css=css) as app:

    gr.HTML("""
    <div class="main-header">
        <h1>🎬 AI Live Translator</h1>
        <p>Real-Time Speech Translation with Whisper AI</p>
    </div>
    """)

    gr.Markdown("""
    ### 🎤 How to use:
    1. Select your target translation language
    2. Click the microphone to start recording
    3. Speak clearly into your microphone
    4. See real-time transcription and translation
    """)

    with gr.Group():
        language_dropdown = gr.Dropdown(
            choices=list(LANGUAGES.keys()),
            value="Bengali",
            label="🌍 Translate To",
            info="Select the language you want to translate to"
        )

        mic_input = gr.Audio(
            sources=["microphone"],
            type="numpy",
            streaming=True,
            label="🎙️ Microphone Input"
        )

    with gr.Row():
        with gr.Column():
            original_output = gr.Textbox(
                label="📝 What You Said (Original)",
                lines=15,
                max_lines=20,
                autoscroll=True,
                interactive=False
            )
        
        with gr.Column():
            translated_output = gr.Textbox(
                label="🌍 Translation",
                lines=15,
                max_lines=20,
                autoscroll=True,
                interactive=False
            )

    reset_btn = gr.Button("🔄 Reset Conversation", variant="secondary", size="lg")

    gr.Markdown("""
    ---
    ### 📋 Supported Languages
    English • Bengali • Hindi • Spanish • French • German • Japanese • Korean • Chinese • Arabic • Russian • Portuguese • Italian
    
    ### ⚡ Features
    - Real-time speech-to-text transcription
    - Instant translation to 13+ languages
    - Side-by-side comparison view
    - Automatic language detection
    - Clean, modern interface
    """)

    # Event handlers
    mic_input.stream(
        fn=process_live_audio,
        inputs=[mic_input, language_dropdown],
        outputs=[original_output, translated_output],
        stream_every=0.3
    )

    reset_btn.click(
        fn=reset_live_state,
        outputs=[original_output, translated_output]
    )

# =========================================================
# LAUNCH
# =========================================================

if __name__ == "__main__":
    app.queue(max_size=20).launch()