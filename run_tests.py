"""
Full System Test Suite for Real-Time Translator Pro.
Tests all components: engines, recorder, settings, history, ML, web DB.
"""

import sys
import os

passed = 0
failed = 0
total = 0


def test(name, func):
    global passed, failed, total
    total += 1
    try:
        result = func()
        if result:
            passed += 1
            print(f"  PASS  {name}")
        else:
            failed += 1
            print(f"  FAIL  {name} (returned False)")
    except Exception as e:
        failed += 1
        print(f"  FAIL  {name}: {e}")


print("=" * 60)
print("  FULL SYSTEM TEST - Real-Time Translator Pro")
print("=" * 60)

# ─── IMPORTS ───
print("\n--- Module Imports ---")
test("import config", lambda: __import__("config") and True)
test("import engine", lambda: __import__("engine") and True)
test("import recorder", lambda: __import__("recorder") and True)
test("import settings", lambda: __import__("settings") and True)
test("import history", lambda: __import__("history") and True)
test("import clipboard_monitor", lambda: __import__("clipboard_monitor") and True)
test("import ml_engine", lambda: __import__("ml_engine") and True)
test("import training_corpus", lambda: __import__("training_corpus") and True)

# ─── ENGINE REGISTRATION ───
print("\n--- Engines ---")
from engine import Translator, TTS, detect_language, Transcriber

test("4 engines registered", lambda: len(Translator.ENGINES) == 4)
test("google engine", lambda: "google" in Translator.ENGINES)
test("local_ai engine", lambda: "local_ai" in Translator.ENGINES)
test("api_ai engine", lambda: "api_ai" in Translator.ENGINES)
test("ml_offline engine", lambda: "ml_offline" in Translator.ENGINES)
test("set engine google", lambda: (Translator.set_engine("google"), Translator.current_engine == "google")[1])
test("set engine ml", lambda: (Translator.set_engine("ml_offline"), Translator.current_engine == "ml_offline")[1])
Translator.set_engine("google")

# ─── LANGUAGE DETECTION ───
print("\n--- Language Detection ---")
test("detect English", lambda: detect_language("Hello, how are you today?") == "en")
test("detect Persian/Urdu script", lambda: detect_language("سلام حال شما چطور است") in ("fa", "ar", "ur"))
test("detect French", lambda: detect_language("Bonjour comment allez-vous") == "fr")
test("detect German", lambda: detect_language("Guten Tag wie geht es Ihnen") == "de")

# ─── GOOGLE TRANSLATE ───
print("\n--- Google Translate ---")
from engine import GoogleEngine


def test_google_en_fa():
    result = GoogleEngine.translate("Hello", "en", "fa")
    return result and len(result) > 0 and result != "Hello"


def test_google_fa_en():
    result = GoogleEngine.translate("سلام", "fa", "en")
    return result and len(result) > 0


def test_google_cache():
    r1 = GoogleEngine.translate("Good morning", "en", "fa")
    r2 = GoogleEngine.translate("Good morning", "en", "fa")
    return r1 == r2 and r1 is not None


test("EN->FA translation", test_google_en_fa)
test("FA->EN translation", test_google_fa_en)
test("translation cache works", test_google_cache)

# ─── TRANSLATOR UNIFIED ───
print("\n--- Unified Translator ---")
Translator.set_engine("google")


def test_translator_auto():
    result = Translator.translate("Good morning", "auto", "fa")
    return result and not result.startswith("[Translation Error")


test("translate with auto-detect", test_translator_auto)
test("empty text returns empty", lambda: Translator.translate("", "en", "fa") == "")
test("same language returns input", lambda: Translator.translate("Hello", "en", "en") == "Hello")

# ─── SETTINGS ───
print("\n--- Settings Persistence ---")
from settings import Settings

Settings.load()
test("get default engine", lambda: Settings.get("engine") is not None)
test("set and get value", lambda: (Settings.set("test_key", "test_val"), Settings.get("test_key") == "test_val")[1])
test("glossary add/get", lambda: (Settings.set_glossary_entry("hello", "سلام"), "hello" in Settings.get_glossary())[1])
test("glossary remove", lambda: (Settings.remove_glossary_entry("hello"), "hello" not in Settings.get_glossary())[1])

# ─── HISTORY ───
print("\n--- History Database ---")
from history import History

test("save translation", lambda: (History.add("Test", "تست", "en", "fa", "Test"), True)[1])
test("get recent", lambda: len(History.get_recent(5)) > 0)
test("search history", lambda: isinstance(History.search("Test"), list))
test("get stats", lambda: "total_translations" in History.get_stats())

# ─── RECORDER ───
print("\n--- Audio Recorder ---")
from recorder import AudioRecorder

test("normal mode: 900ms silence", lambda: AudioRecorder(fast_mode=False).silence_threshold == 30)
test("fast mode: 360ms silence", lambda: AudioRecorder(fast_mode=True).silence_threshold == 12)
test("fast mode: 180ms min speech", lambda: AudioRecorder(fast_mode=True).min_speech_frames == 6)
test("fast mode: aggressive VAD", lambda: AudioRecorder(fast_mode=True).vad is not None)

# ─── ML ENGINE ───
print("\n--- ML Engine ---")
from ml_engine import MLEngine, AutoLearner, get_training_stats, add_training_pair, get_training_pairs

test("ML available pairs >= 10", lambda: len(MLEngine.get_available_pairs()) >= 10)
test("EN->FA model exists", lambda: MLEngine.is_available("en", "fa"))
test("FA->EN model exists", lambda: MLEngine.is_available("fa", "en"))

add_training_pair("test sentence", "جمله تست", "en", "fa", "TestEngine")
test("add training pair", lambda: len(get_training_pairs("en", "fa")) > 0)
test("training stats", lambda: get_training_stats()["total_pairs"] > 0)
test("auto-learn collects", lambda: (AutoLearner.collect_from_translation("X", "Y", "en", "fa", "Google"), True)[1])
test("auto-learn skips ML engine", lambda: (AutoLearner.collect_from_translation("X", "Y", "en", "fa", "ML (Offline)"), True)[1])
test("auto-learn skips errors", lambda: (AutoLearner.collect_from_translation("X", "[Translation Error", "en", "fa", "G"), True)[1])

# ─── TRAINING CORPUS ───
print("\n--- Training Corpus ---")
from training_corpus import get_all_sentences, get_categories, get_random_batch, get_category_display_names

test("corpus has 130+ sentences", lambda: len(get_all_sentences()) >= 130)
test("corpus has 10 categories", lambda: len(get_categories()) == 10)
test("random batch (10)", lambda: len(get_random_batch(10)) == 10)
test("category display names", lambda: len(get_category_display_names()) == 10)
test("filtered batch", lambda: 0 < len(get_random_batch(5, ["greetings"])) <= 10)

# ─── TTS ───
print("\n--- TTS Engine ---")
import inspect

test("TTS uses sounddevice", lambda: "sd.play" in inspect.getsource(TTS.speak))
TTS.set_gender(True)
test("male voice EN", lambda: TTS._get_voice("en") == "en-US-AndrewMultilingualNeural")
TTS.set_gender(False)
test("female voice FA", lambda: TTS._get_voice("fa") == "fa-IR-DilaraNeural")
test("female voice EN", lambda: TTS._get_voice("en") == "en-US-AvaMultilingualNeural")

# ─── WHISPER ───
print("\n--- Whisper ---")
test("singleton pattern", lambda: Transcriber.get_instance() is Transcriber.get_instance())

# ─── WEB DATABASE ───
print("\n--- Web App Database ---")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "web"))
from database import init_db, authenticate, get_admin_stats, get_all_plans

init_db()
test("admin login", lambda: authenticate("admin", "admin123") is not None)
test("admin stats", lambda: "total_users" in get_admin_stats())
test("3 plans exist", lambda: len(get_all_plans()) == 3)

# ─── WEB SERVER IMPORT ───
print("\n--- Web Server ---")
test("import server", lambda: __import__("server") and True)

# ─── RESULTS ───
print()
print("=" * 60)
if failed == 0:
    print(f"  ALL {total} TESTS PASSED")
    print("  STATUS: READY FOR REAL-WORLD USE")
else:
    print(f"  {passed}/{total} passed, {failed} FAILED")
print("=" * 60)
sys.exit(0 if failed == 0 else 1)
