"""
Real-Time Translator Pro
========================
Commercial-grade real-time translator with:

- 3 Translation Engines: Google Translate, Local AI (Ollama), Remote AI API
- Voice Recognition with auto language detection (faster-whisper)
- Natural Text-to-Speech with male/female voices (Edge TTS)
- Two-way Conversation Mode with auto speaker detection
- Clipboard Monitor with global hotkey (Ctrl+Shift+T)
- Persistent Settings (JSON) and Translation History (SQLite)
- Custom Glossary for domain-specific terms
- Searchable history with TXT/CSV export
- Modern dark/light theme UI

Usage:
    python main.py

Keyboard Shortcuts:
    Ctrl+R           - Toggle voice recording
    Ctrl+Enter       - Translate text
    Ctrl+Shift+T     - Translate clipboard (global, works from any app)
"""

from app import TranslatorApp


def main():
    app = TranslatorApp()
    app.mainloop()


if __name__ == "__main__":
    main()
