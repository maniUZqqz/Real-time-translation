"""
Core translation engine: Speech-to-Text, Multi-Engine Translation, Text-to-Speech.

Engines:
1. Google Translate (free, fast)
2. Local AI (Ollama / OpenAI-compatible)
3. Remote AI API (OpenAI, Claude, DeepSeek, etc.)

Features: auto language detection, glossary support, caching.
"""

import asyncio
import io
import re
import threading

import edge_tts
import numpy as np
import requests
import sounddevice as sd
from deep_translator import GoogleTranslator
from faster_whisper import WhisperModel
from pydub import AudioSegment

import config
from settings import Settings


# ═══════════════════════════════════════════
#  Language Detection
# ═══════════════════════════════════════════

def detect_language(text: str) -> str:
    """Detect language of text. Returns language code or 'unknown'."""
    try:
        from langdetect import detect
        detected = detect(text)
        # Map langdetect codes to our codes
        mapping = {"zh-cn": "zh-CN", "zh-tw": "zh-CN"}
        return mapping.get(detected, detected)
    except Exception:
        return "unknown"


# ═══════════════════════════════════════════
#  Glossary
# ═══════════════════════════════════════════

class Glossary:
    """Apply user-defined term translations before/after engine translation."""

    @staticmethod
    def apply_pre(text: str) -> tuple[str, dict]:
        """Replace glossary terms with placeholders before translation."""
        glossary = Settings.get_glossary()
        if not glossary:
            return text, {}

        replacements = {}
        for term, translation in glossary.items():
            pattern = re.compile(re.escape(term), re.IGNORECASE)
            if pattern.search(text):
                placeholder = f"__GLOSS_{len(replacements)}__"
                text = pattern.sub(placeholder, text)
                replacements[placeholder] = translation
        return text, replacements

    @staticmethod
    def apply_post(text: str, replacements: dict) -> str:
        """Replace placeholders with glossary translations."""
        for placeholder, translation in replacements.items():
            text = text.replace(placeholder, translation)
        return text


# ═══════════════════════════════════════════
#  Speech-to-Text (Whisper)
# ═══════════════════════════════════════════

class Transcriber:
    """Speech-to-text using faster-whisper with auto language detection."""

    _instance = None
    _lock = threading.Lock()

    def __init__(self):
        self.model = None

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    def load_model(self, model_size=None, on_progress=None):
        if self.model is not None:
            return
        size = model_size or Settings.get("whisper_model", config.WHISPER_MODEL)
        if on_progress:
            on_progress(f"Loading Whisper model ({size})...")
        self.model = WhisperModel(size, device="cpu", compute_type="int8")
        if on_progress:
            on_progress("Model loaded.")

    def transcribe(self, audio_data: np.ndarray, language: str = None) -> tuple[str, str]:
        """
        Transcribe audio to text.
        Returns: (text, detected_language_code)
        """
        if self.model is None:
            return "", ""

        audio_float = audio_data.astype(np.float32) / 32768.0

        # If auto-detect, let Whisper detect language
        lang_param = None if (language == "auto" or not language) else language

        segments, info = self.model.transcribe(
            audio_float,
            language=lang_param,
            beam_size=5,
            vad_filter=True,
            vad_parameters=dict(min_silence_duration_ms=500, speech_pad_ms=200),
        )

        text_parts = []
        for seg in segments:
            text_parts.append(seg.text.strip())

        detected_lang = info.language if info.language else (language or "en")
        return " ".join(text_parts), detected_lang


# ═══════════════════════════════════════════
#  Translation Engines
# ═══════════════════════════════════════════

class GoogleEngine:
    """Google Translate - free, fast."""
    name = "Google Translate"
    _cache = {}

    @staticmethod
    def translate(text: str, source: str, target: str) -> str:
        cache_key = (text, source, target)
        if cache_key in GoogleEngine._cache:
            return GoogleEngine._cache[cache_key]

        src = "auto" if source in ("auto", "unknown") else source
        result = GoogleTranslator(source=src, target=target).translate(text)
        if result:
            GoogleEngine._cache[cache_key] = result
            if len(GoogleEngine._cache) > 2000:
                keys = list(GoogleEngine._cache.keys())
                for k in keys[:1000]:
                    del GoogleEngine._cache[k]
            return result
        return text


class LocalAIEngine:
    """Local AI translation via Ollama or OpenAI-compatible server."""
    name = "Local AI"

    @classmethod
    def _settings(cls):
        return (
            Settings.get("local_ai_url"),
            Settings.get("local_ai_model"),
            Settings.get("local_ai_type"),
        )

    @classmethod
    def translate(cls, text: str, source: str, target: str) -> str:
        url, model, ai_type = cls._settings()
        src_name = config.LANG_FULL_NAMES.get(source, source)
        tgt_name = config.LANG_FULL_NAMES.get(target, target)
        prompt = config.TRANSLATE_SYSTEM_PROMPT.format(
            source_lang=src_name, target_lang=tgt_name
        )

        if ai_type == "ollama":
            payload = {
                "model": model,
                "prompt": f"{prompt}\n\nText to translate:\n{text}",
                "stream": False,
            }
            resp = requests.post(url, json=payload, timeout=120)
            resp.raise_for_status()
            result = resp.json().get("response", "").strip()
        else:
            headers = {"Content-Type": "application/json"}
            payload = {
                "model": model,
                "messages": [
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": text},
                ],
                "temperature": 0.3,
            }
            resp = requests.post(url, json=payload, headers=headers, timeout=120)
            resp.raise_for_status()
            result = resp.json()["choices"][0]["message"]["content"].strip()

        # Clean up: remove thinking tags if model outputs them
        result = re.sub(r"<think>.*?</think>", "", result, flags=re.DOTALL).strip()
        return result


class APIEngine:
    """Remote AI API translation (OpenAI, Claude, DeepSeek, etc.)."""
    name = "AI API"

    @classmethod
    def _settings(cls):
        return (
            Settings.get("api_ai_base_url"),
            Settings.get("api_ai_key"),
            Settings.get("api_ai_model"),
        )

    @classmethod
    def translate(cls, text: str, source: str, target: str) -> str:
        base_url, api_key, model = cls._settings()
        if not base_url or not api_key or not model:
            raise ValueError("API not configured. Go to Settings tab.")

        src_name = config.LANG_FULL_NAMES.get(source, source)
        tgt_name = config.LANG_FULL_NAMES.get(target, target)
        prompt = config.TRANSLATE_SYSTEM_PROMPT.format(
            source_lang=src_name, target_lang=tgt_name
        )

        url = base_url.rstrip("/") + "/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": prompt},
                {"role": "user", "content": text},
            ],
            "temperature": 0.3,
        }
        resp = requests.post(url, json=payload, headers=headers, timeout=60)
        resp.raise_for_status()
        result = resp.json()["choices"][0]["message"]["content"].strip()
        result = re.sub(r"<think>.*?</think>", "", result, flags=re.DOTALL).strip()
        return result


# ═══════════════════════════════════════════
#  Unified Translator
# ═══════════════════════════════════════════

class _MLEngineProxy:
    """Lazy proxy for MLEngine to avoid importing heavy ML libs at startup."""
    name = "ML (Offline)"

    @staticmethod
    def translate(text: str, source: str, target: str) -> str:
        from ml_engine import MLEngine
        return MLEngine.translate(text, source, target)


class Translator:
    """Multi-engine translator with glossary support and auto-learning."""

    ENGINES = {
        "google": GoogleEngine,
        "local_ai": LocalAIEngine,
        "api_ai": APIEngine,
        "ml_offline": _MLEngineProxy,
    }

    current_engine = "google"

    @classmethod
    def set_engine(cls, engine_name: str):
        if engine_name in cls.ENGINES:
            cls.current_engine = engine_name
            Settings.set("engine", engine_name)

    @classmethod
    def get_engine_name(cls) -> str:
        return cls.ENGINES[cls.current_engine].name

    @classmethod
    def translate(cls, text: str, source: str, target: str) -> str:
        if not text or not text.strip():
            return ""
        if source == target:
            return text

        # Auto-detect language if needed
        if source in ("auto", "unknown", ""):
            source = detect_language(text)
            if source == "unknown":
                source = "en"  # fallback
            if source == target:
                return text

        # Apply glossary pre-processing
        processed_text, replacements = Glossary.apply_pre(text)

        # Translate
        engine = cls.ENGINES[cls.current_engine]
        try:
            result = engine.translate(processed_text, source, target)
        except Exception as e:
            return f"[Translation Error: {e}]"

        # Apply glossary post-processing
        if replacements:
            result = Glossary.apply_post(result, replacements)

        # Auto-learn: save pair for ML training (from non-ML engines)
        if result and not result.startswith("[Translation Error"):
            try:
                from ml_engine import AutoLearner
                AutoLearner.collect_from_translation(
                    text, result, source, target, engine.name
                )
            except ImportError:
                pass

        return result


# ═══════════════════════════════════════════
#  Text-to-Speech (Edge TTS)
# ═══════════════════════════════════════════

class TTS:
    """Text-to-Speech using edge-tts with natural prosody."""

    _use_male = False

    @classmethod
    def set_gender(cls, male: bool):
        cls._use_male = male
        Settings.set("male_voice", male)

    @staticmethod
    def _get_voice(lang_code: str) -> str:
        if TTS._use_male and lang_code in config.MALE_VOICES:
            return config.MALE_VOICES[lang_code]
        return config.LANGUAGES.get(lang_code, ("", "en-US-AvaMultilingualNeural", "female"))[1]

    @staticmethod
    async def _synthesize(text: str, voice: str) -> bytes:
        communicate = edge_tts.Communicate(
            text, voice,
            rate=Settings.get("tts_rate", "+0%"),
            pitch=Settings.get("tts_pitch", "+0Hz"),
            volume="+0%",
        )
        audio_data = b""
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio_data += chunk["data"]
        return audio_data

    @staticmethod
    def speak(text: str, lang_code: str, on_done=None):
        if not text or not text.strip():
            return

        voice = TTS._get_voice(lang_code)

        def _run():
            try:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                audio_bytes = loop.run_until_complete(TTS._synthesize(text, voice))
                loop.close()

                if audio_bytes:
                    audio = AudioSegment.from_mp3(io.BytesIO(audio_bytes))
                    # Convert to numpy array for sounddevice playback
                    samples = np.array(audio.get_array_of_samples(), dtype=np.float32)
                    samples = samples / (2 ** 15)  # normalize int16 to float
                    if audio.channels == 2:
                        samples = samples.reshape((-1, 2))
                    sd.play(samples, samplerate=audio.frame_rate)
                    sd.wait()  # block until done
            except Exception as e:
                print(f"TTS error: {e}")
            finally:
                if on_done:
                    on_done()

        thread = threading.Thread(target=_run, daemon=True)
        thread.start()
        return thread
