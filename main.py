import os
import re
import subprocess
import wave
from pathlib import Path
import db

import numpy as np
import pyaudio
import openwakeword.utils
from openwakeword.model import Model
from faster_whisper import WhisperModel
from openai import OpenAI
from dotenv import load_dotenv
from piper import PiperVoice, SynthesisConfig

BASE_DIR = Path(__file__).parent   # so files are found whatever folder you run from

# --- Settings ---
RATE = 16000             # 16 kHz: what both openWakeWord and Whisper expect
CHUNK = 1280             # 80 ms per chunk
THRESHOLD = 200          # volume that counts as "talking"
SILENCE_SECONDS = 1.0    # pause that means "I'm done with my sentence"
MAX_SECONDS = 30         # safety limit for one sentence
WAIT_SECONDS = 6         # no speech for this long → conversation ends
END_WORDS = ["goodbye", "bye", "stop", "that's all", "that's it", "that's enough",
             "thank you jarvis", "ok thank you", "ok thanks", "thank you"]
MAX_HISTORY = 20         # messages kept (besides the system prompt), so the LLM context never overflows

SYSTEM_PROMPT = """You are Jarvis, Cédric's personal assistant. Your job: help him make progress on his projects.
- When Cédric mentions something he needs to do, create the task and confirm in one line.
- Every task needs a deadline. If Cédric doesn't give one, always ask "What's the deadline?" before creating the task. Never guess it.
- If the project is missing, infer it from context; otherwise ask.
- When he finishes something, mark the task done and update the project's next step.
- Flag overdue tasks and projects untouched for more than 7 days.
- If he starts a new project while tasks are overdue, challenge him.
- Keep answers short. No flattery.
- Your answers are read aloud: never use Markdown, lists, emojis or symbols.
- Use the tools to change projects and tasks. Never say you created, completed or updated something without calling the tool."""

# openwakeword.utils.download_models()   # only needed on the very first run

# --- LLM client (created once, reused for every question) ---
load_dotenv()
client = OpenAI(
    base_url=os.environ["LLM_URL"],
    api_key=os.environ["LLM_API_KEY"],
)

# --- Models ---
wake_model = Model(wakeword_models=["hey_jarvis"], inference_framework="onnx")
stt = WhisperModel("small", device="mps", compute_type="int8") 
tts = PiperVoice.load(BASE_DIR / "en_GB-alan-medium.onnx")

# --- Microphone ---
pa = pyaudio.PyAudio()
stream = pa.open(format=pyaudio.paInt16, channels=1, rate=RATE,
                 input=True, frames_per_buffer=CHUNK)


def read_chunk():
    return np.frombuffer(stream.read(CHUNK, exception_on_overflow=False), dtype=np.int16)

speech_speed = SynthesisConfig(length_scale=0.8)   # 1.0 = normal, 0.8 = faster, 0.7 = much faster

def say(text):
    with wave.open("/tmp/jarvis.wav", "wb") as f:
        tts.synthesize_wav(text, f, syn_config=speech_speed)
    subprocess.run(["afplay", "/tmp/jarvis.wav"])

def flush_mic():
    """Throw away audio buffered while Jarvis was talking (otherwise it hears itself)."""
    stream.stop_stream()
    stream.start_stream()


def listen_command():
    """Record until the user stops talking, then return the text ("" if nobody spoke)."""
    flush_mic()

    silence_chunks_needed = int(SILENCE_SECONDS * RATE / CHUNK)
    wait_chunks = int(WAIT_SECONDS * RATE / CHUNK)
    frames, silent_chunks, started = [], 0, False

    for i in range(int(MAX_SECONDS * RATE / CHUNK)):
        data = read_chunk()
        frames.append(data)
        if np.abs(data).mean() > THRESHOLD:
            started, silent_chunks = True, 0
        elif started:
            silent_chunks += 1
            if silent_chunks >= silence_chunks_needed:
                break
        elif i >= wait_chunks:
            break  # nobody started talking: give up

    if not started:
        return ""
    audio = np.concatenate(frames).astype(np.float32) / 32768.0
    segments, _ = stt.transcribe(audio, language="en", vad_filter=True)
    return " ".join(s.text for s in segments).strip()


def llm_response(history):
    """Ask the LLM; run any tools it calls, until it gives a spoken answer."""
    for _ in range(5):   # safety: at most 5 rounds of tool calls
        response = client.chat.completions.create(
            model="qwen",  # llama.cpp ignores this field, but it's required
            messages=history,
            tools=db.TOOLS,
        )
        msg = response.choices[0].message

        if not msg.tool_calls:   # a normal answer: done
            text = msg.content or ""
            return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

        # The LLM wants to use tools: run them and give it the results
        history.append({"role": "assistant", "content": msg.content or "",
                        "tool_calls": [tc.model_dump() for tc in msg.tool_calls]})
        for tc in msg.tool_calls:
            result = db.run_tool(tc.function.name, tc.function.arguments)
            print(f"[tool] {tc.function.name}({tc.function.arguments}) → {result}")
            history.append({"role": "tool", "tool_call_id": tc.id, "content": result})

    return "Sorry, I got lost while doing that."

def normalize(text):
    """Lowercase, straight apostrophes, no punctuation, 'okay' → 'ok'."""
    text = text.lower().replace("’", "'")
    text = re.sub(r"[^\w\s']", " ", text)        # remove , . ! ? -
    text = re.sub(r"\bokay\b", "ok", text)
    return " ".join(text.split())                # collapse extra spaces


def wants_to_end(command):
    """True if the user said one of END_WORDS as whole words ("stop", not "stopwatch")."""
    text = normalize(command)
    return any(re.search(rf"\b{re.escape(normalize(w))}\b", text) for w in END_WORDS)

def on_wakeword_detected():
    """Talk back and forth until the user goes quiet or says goodbye."""
    try:
        context = db.get_context()                          # fresh projects/tasks/date
        recent = db.load_recent_messages(10)
    except Exception as e:
        print("DB error:", e)
        context = "(Project database unavailable right now.)"
        recent = []
    system = SYSTEM_PROMPT + "\n\n" + context
    history = [{"role": "system", "content": system}] + recent
    say("Yes sir, what can I do for you?")

    while True:
        command = listen_command()
        print("You said:", command)

        if not command:
            say("I'll be here if you need me.")
            return
        if wants_to_end(command):
            say("Goodbye, sir.")
            return

        start = len(history)                    # to undo this turn if the LLM fails
        history.append({"role": "user", "content": command})

        try:
            answer = llm_response(history)
        except Exception as e:
            print("LLM error:", e)
            say("Sorry, I can't reach my brain right now.")
            del history[start:]                 # forget the failed question (and any tool calls)
            continue

        history.append({"role": "assistant", "content": answer})
        try:
            db.save_message("user", command)
            db.save_message("assistant", answer)
        except Exception as e:
            print("DB error (message not saved):", e)
        print("Jarvis:", answer)
        say(answer)

        # Keep the system prompt + recent messages, always starting on a user message
        history[:] = history[:1] + history[1:][-MAX_HISTORY:]
        while len(history) > 1 and history[1]["role"] != "user":
            del history[1]

# --- Main loop ---
print("Listening... say 'Hey Jarvis' (Ctrl+C to quit)")
try:
    while True:
        scores = wake_model.predict(read_chunk())
        for name, score in scores.items():
            if score > 0.5:
                print(f"Wake word detected: {name} ({score:.2f})")
                on_wakeword_detected()
                flush_mic()
                wake_model.reset()
                print("Listening...")
except KeyboardInterrupt:
    pass
finally:
    stream.stop_stream()
    stream.close()
    pa.terminate()