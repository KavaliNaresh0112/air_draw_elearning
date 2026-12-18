"""Live speech-to-text captions (runs in background threads)."""
import threading, datetime, os


class CaptionEngine:
    def __init__(self, lang="en-IN", log_path="outputs/transcript.txt"):
        self.lang, self.log_path = lang, log_path
        self.lines, self.status = [], "off"
        self._stop, self._lock = None, threading.Lock()
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)

    def start(self):
        if self._stop:
            return True
        try:
            import speech_recognition as sr
        except ImportError:
            self.status = "install SpeechRecognition+PyAudio"
            return False
        try:
            self.sr = sr
            self.rec = sr.Recognizer()
            self.rec.dynamic_energy_threshold = True
            self.mic = sr.Microphone()
            with self.mic as src:
                self.rec.adjust_for_ambient_noise(src, 0.8)
            self._stop = self.rec.listen_in_background(
                self.mic, self._on_audio, phrase_time_limit=6)
            self.status = "listening"
            return True
        except Exception as e:  # no mic / PyAudio missing
            self.status = f"mic error: {e}"[:60]
            return False

    def stop(self):
        if self._stop:
            self._stop(wait_for_stop=False)
            self._stop = None
        self.status = "off"

    def _on_audio(self, rec, audio):
        # recognise in a separate thread so listening is never blocked
        threading.Thread(target=self._recognise, args=(audio,), daemon=True).start()

    def _recognise(self, audio):
        try:
            text = self.rec.recognize_google(audio, language=self.lang).strip()
        except self.sr.UnknownValueError:
            return
        except Exception:
            self.status = "offline / service error"
            return
        self.status = "listening"
        with self._lock:
            self.lines.append(text)
            self.lines = self.lines[-50:]
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(f"[{datetime.datetime.now():%H:%M:%S}] {text}\n")

    def latest(self, n=2):
        with self._lock:
            return list(self.lines[-n:])
