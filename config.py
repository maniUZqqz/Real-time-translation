"""
Configuration for the Real-Time Translator application.
"""

# ── Translation Engines ──

# Engine choices: "google", "local_ai", "api_ai"
DEFAULT_ENGINE = "google"

# Local AI (Ollama or any OpenAI-compatible local server)
LOCAL_AI_URL = "http://192.168.10.80:11434/api/generate"
LOCAL_AI_MODEL = "qwen3-coder:30b"
LOCAL_AI_TYPE = "ollama"  # "ollama" or "openai_compatible"

# Remote AI API (OpenAI, Claude, DeepSeek, etc.)
API_AI_BASE_URL = ""   # e.g. https://api.openai.com/v1
API_AI_KEY = ""        # your API key
API_AI_MODEL = ""      # e.g. gpt-4o, claude-sonnet-4-20250514

# Translation system prompt for AI engines
TRANSLATE_SYSTEM_PROMPT = """You are a professional translator. Translate the following text from {source_lang} to {target_lang}.

Rules:
- Output ONLY the translated text, nothing else
- Preserve the original meaning, tone, and nuance
- Use natural, fluent language that sounds like a native speaker wrote it
- For idioms and expressions, translate the meaning not word-by-word
- Keep proper nouns unchanged
- Do NOT add explanations, notes, or alternatives"""

# ── Supported Languages ──

LANGUAGES = {
    "fa": ("فارسی", "fa-IR-DilaraNeural", "female"),
    "en": ("English", "en-US-AvaMultilingualNeural", "female"),
    "ar": ("العربية", "ar-SA-ZariyahNeural", "female"),
    "tr": ("Türkçe", "tr-TR-EmelNeural", "female"),
    "de": ("Deutsch", "de-DE-KatjaNeural", "female"),
    "fr": ("Français", "fr-FR-DeniseNeural", "female"),
    "es": ("Español", "es-ES-ElviraNeural", "female"),
    "it": ("Italiano", "it-IT-ElsaNeural", "female"),
    "ru": ("Русский", "ru-RU-SvetlanaNeural", "female"),
    "zh-CN": ("中文", "zh-CN-XiaoxiaoNeural", "female"),
    "ja": ("日本語", "ja-JP-NanamiNeural", "female"),
    "ko": ("한국어", "ko-KR-SunHiNeural", "female"),
    "pt": ("Português", "pt-BR-FranciscaNeural", "female"),
    "hi": ("हिन्दी", "hi-IN-SwaraNeural", "female"),
    "nl": ("Nederlands", "nl-NL-ColetteNeural", "female"),
    "sv": ("Svenska", "sv-SE-SofieNeural", "female"),
    "pl": ("Polski", "pl-PL-AgnieszkaNeural", "female"),
    "uk": ("Українська", "uk-UA-PolinaNeural", "female"),
    "cs": ("Čeština", "cs-CZ-VlastaNeural", "female"),
    "az": ("Azərbaycanca", "az-AZ-BanuNeural", "female"),
    "ku": ("کوردی", "ar-IQ-RanaNeural", "female"),
}

# Language full names (for AI prompts)
LANG_FULL_NAMES = {
    "fa": "Persian (Farsi)",
    "en": "English",
    "ar": "Arabic",
    "tr": "Turkish",
    "de": "German",
    "fr": "French",
    "es": "Spanish",
    "it": "Italian",
    "ru": "Russian",
    "zh-CN": "Chinese (Simplified)",
    "ja": "Japanese",
    "ko": "Korean",
    "pt": "Portuguese",
    "hi": "Hindi",
    "nl": "Dutch",
    "sv": "Swedish",
    "pl": "Polish",
    "uk": "Ukrainian",
    "cs": "Czech",
    "az": "Azerbaijani",
    "ku": "Kurdish",
}

MALE_VOICES = {
    "fa": "fa-IR-FaridNeural",
    "en": "en-US-AndrewMultilingualNeural",
    "ar": "ar-SA-HamedNeural",
    "tr": "tr-TR-AhmetNeural",
    "de": "de-DE-ConradNeural",
    "fr": "fr-FR-HenriNeural",
    "es": "es-ES-AlvaroNeural",
    "ru": "ru-RU-DmitryNeural",
    "zh-CN": "zh-CN-YunxiNeural",
    "ja": "ja-JP-KeitaNeural",
}

# Edge TTS prosody
TTS_RATE = "+0%"
TTS_PITCH = "+0Hz"
TTS_VOLUME = "+0%"

# Whisper
WHISPER_MODEL = "small"

# Default language pair
DEFAULT_SOURCE = "en"
DEFAULT_TARGET = "fa"

# Audio
SAMPLE_RATE = 16000
CHANNELS = 1
BLOCK_DURATION_MS = 30
VAD_AGGRESSIVENESS = 2
SILENCE_THRESHOLD = 30
MIN_SPEECH_FRAMES = 10

# UI
WINDOW_WIDTH = 1000
WINDOW_HEIGHT = 780
FONT_FAMILY = "Segoe UI"
FONT_SIZE = 14
