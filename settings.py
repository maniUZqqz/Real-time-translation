"""
Persistent settings manager. Saves/loads all user preferences to settings.json.
"""

import json
import os

SETTINGS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "settings.json")

_DEFAULTS = {
    # Engine
    "engine": "google",
    "local_ai_url": "http://192.168.10.80:11434/api/generate",
    "local_ai_model": "qwen3-coder:30b",
    "local_ai_type": "ollama",
    "api_ai_base_url": "",
    "api_ai_key": "",
    "api_ai_model": "",

    # Languages
    "source_lang": "en",
    "target_lang": "fa",
    "auto_detect": True,

    # Voice
    "auto_speak": True,
    "male_voice": False,
    "tts_rate": "+0%",
    "tts_pitch": "+0Hz",

    # Whisper
    "whisper_model": "small",

    # Clipboard
    "clipboard_monitor": False,

    # UI
    "theme": "dark",
    "font_size": 14,
    "always_on_top": False,
    "minimize_to_tray": False,

    # Glossary
    "glossary": {},
}


class Settings:
    """Thread-safe singleton settings manager."""

    _data = None

    @classmethod
    def load(cls):
        if cls._data is not None:
            return
        cls._data = dict(_DEFAULTS)
        if os.path.exists(SETTINGS_FILE):
            try:
                with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
                    saved = json.load(f)
                cls._data.update(saved)
            except Exception:
                pass

    @classmethod
    def save(cls):
        if cls._data is None:
            return
        try:
            with open(SETTINGS_FILE, "w", encoding="utf-8") as f:
                json.dump(cls._data, f, indent=2, ensure_ascii=False)
        except Exception as e:
            print(f"Settings save error: {e}")

    @classmethod
    def get(cls, key: str, default=None):
        cls.load()
        return cls._data.get(key, default if default is not None else _DEFAULTS.get(key))

    @classmethod
    def set(cls, key: str, value):
        cls.load()
        cls._data[key] = value
        cls.save()

    @classmethod
    def set_many(cls, updates: dict):
        cls.load()
        cls._data.update(updates)
        cls.save()

    @classmethod
    def get_all(cls) -> dict:
        cls.load()
        return dict(cls._data)

    @classmethod
    def get_glossary(cls) -> dict:
        cls.load()
        return cls._data.get("glossary", {})

    @classmethod
    def set_glossary_entry(cls, term: str, translation: str):
        cls.load()
        if "glossary" not in cls._data:
            cls._data["glossary"] = {}
        cls._data["glossary"][term.lower()] = translation
        cls.save()

    @classmethod
    def remove_glossary_entry(cls, term: str):
        cls.load()
        cls._data.get("glossary", {}).pop(term.lower(), None)
        cls.save()
