"""
Offline Machine Learning Translation Engine.
Uses MarianMT (Helsinki-NLP) as base, fine-tunes on collected translation pairs.

Features:
- Pre-trained base model for instant offline translation
- Learns from translations by other engines (Google, Local AI, API)
- Manual training trigger: collect pairs from other engines and fine-tune
- Progressive improvement: saves checkpoints after each training session
- Training data stored in SQLite for persistence

Supported language pairs (base models):
- en <-> fa (English <-> Persian)
- en <-> ar, en <-> tr, en <-> de, en <-> fr, en <-> es, en <-> ru, etc.
"""

import json
import os
import sqlite3
import threading
import time
from pathlib import Path

import numpy as np

# Lazy imports for heavy ML libraries
_transformers_loaded = False
_MarianMTModel = None
_MarianTokenizer = None
_torch = None


def _load_ml_libs():
    """Lazy-load transformers and torch to avoid slow startup."""
    global _transformers_loaded, _MarianMTModel, _MarianTokenizer, _torch
    if _transformers_loaded:
        return True
    try:
        import torch
        from transformers import MarianMTModel, MarianTokenizer
        _torch = torch
        _MarianMTModel = MarianMTModel
        _MarianTokenizer = MarianTokenizer
        _transformers_loaded = True
        return True
    except ImportError:
        return False


# ═══════════════════════════════════════
#  Training Data Storage
# ═══════════════════════════════════════

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ml_data")
DB_PATH = os.path.join(DATA_DIR, "training_data.db")
MODELS_DIR = os.path.join(DATA_DIR, "models")


def _ensure_dirs():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)


def _get_db():
    _ensure_dirs()
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("""
        CREATE TABLE IF NOT EXISTS training_pairs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_text TEXT NOT NULL,
            target_text TEXT NOT NULL,
            source_lang TEXT NOT NULL,
            target_lang TEXT NOT NULL,
            source_engine TEXT NOT NULL,
            quality_score REAL DEFAULT 1.0,
            used_in_training INTEGER DEFAULT 0,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS training_sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            lang_pair TEXT NOT NULL,
            pairs_used INTEGER NOT NULL,
            loss_start REAL,
            loss_end REAL,
            duration_seconds REAL,
            created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.execute("""
        CREATE INDEX IF NOT EXISTS idx_pairs_lang ON training_pairs(source_lang, target_lang)
    """)
    conn.commit()
    return conn


def add_training_pair(source_text: str, target_text: str,
                      source_lang: str, target_lang: str,
                      source_engine: str, quality_score: float = 1.0):
    """Save a translation pair for future training."""
    conn = _get_db()
    try:
        # Avoid exact duplicates
        existing = conn.execute(
            "SELECT id FROM training_pairs WHERE source_text=? AND target_text=? AND source_lang=? AND target_lang=?",
            (source_text, target_text, source_lang, target_lang)
        ).fetchone()
        if existing:
            return

        conn.execute(
            """INSERT INTO training_pairs (source_text, target_text, source_lang, target_lang, source_engine, quality_score)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (source_text, target_text, source_lang, target_lang, source_engine, quality_score)
        )
        conn.commit()
    finally:
        conn.close()


def get_training_pairs(source_lang: str, target_lang: str, limit: int = 0) -> list:
    """Get training pairs for a language direction."""
    conn = _get_db()
    try:
        if limit > 0:
            rows = conn.execute(
                "SELECT * FROM training_pairs WHERE source_lang=? AND target_lang=? ORDER BY quality_score DESC LIMIT ?",
                (source_lang, target_lang, limit)
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM training_pairs WHERE source_lang=? AND target_lang=? ORDER BY quality_score DESC",
                (source_lang, target_lang)
            ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def get_training_stats() -> dict:
    """Get statistics about training data."""
    conn = _get_db()
    try:
        total = conn.execute("SELECT COUNT(*) FROM training_pairs").fetchone()[0]
        by_pair = conn.execute(
            "SELECT source_lang || '->' || target_lang as pair, COUNT(*) as cnt FROM training_pairs GROUP BY pair ORDER BY cnt DESC"
        ).fetchall()
        sessions = conn.execute(
            "SELECT * FROM training_sessions ORDER BY created_at DESC LIMIT 10"
        ).fetchall()
        return {
            "total_pairs": total,
            "by_pair": {r["pair"]: r["cnt"] for r in by_pair},
            "recent_sessions": [dict(r) for r in sessions],
        }
    finally:
        conn.close()


# ═══════════════════════════════════════
#  MarianMT Model Manager
# ═══════════════════════════════════════

# Helsinki-NLP model names for language pairs
MARIAN_MODELS = {
    ("en", "fa"): "Helsinki-NLP/opus-mt-en-fa",
    ("fa", "en"): "Helsinki-NLP/opus-mt-tc-big-fa-en",
    ("en", "ar"): "Helsinki-NLP/opus-mt-en-ar",
    ("ar", "en"): "Helsinki-NLP/opus-mt-ar-en",
    ("en", "tr"): "Helsinki-NLP/opus-mt-en-tr",
    ("tr", "en"): "Helsinki-NLP/opus-mt-tr-en",
    ("en", "de"): "Helsinki-NLP/opus-mt-en-de",
    ("de", "en"): "Helsinki-NLP/opus-mt-de-en",
    ("en", "fr"): "Helsinki-NLP/opus-mt-en-fr",
    ("fr", "en"): "Helsinki-NLP/opus-mt-fr-en",
    ("en", "es"): "Helsinki-NLP/opus-mt-en-es",
    ("es", "en"): "Helsinki-NLP/opus-mt-es-en",
    ("en", "ru"): "Helsinki-NLP/opus-mt-en-ru",
    ("ru", "en"): "Helsinki-NLP/opus-mt-ru-en",
    ("en", "zh"): "Helsinki-NLP/opus-mt-en-zh",
    ("zh-CN", "en"): "Helsinki-NLP/opus-mt-zh-en",
    ("en", "ja"): "Helsinki-NLP/opus-mt-en-jap",
    ("ja", "en"): "Helsinki-NLP/opus-mt-jap-en",
}


class MLTranslationModel:
    """Manages a single MarianMT model for one language pair."""

    def __init__(self, source_lang: str, target_lang: str):
        self.source_lang = source_lang
        self.target_lang = target_lang
        self.pair_key = f"{source_lang}-{target_lang}"
        self.model = None
        self.tokenizer = None
        self._loaded = False

        # Check for fine-tuned model first, then base model
        self.finetuned_path = os.path.join(MODELS_DIR, self.pair_key)
        self.base_model_name = MARIAN_MODELS.get(
            (source_lang, target_lang),
            MARIAN_MODELS.get((source_lang.split("-")[0], target_lang.split("-")[0]))
        )

    def load(self, on_progress=None):
        """Load the model (fine-tuned if available, else base)."""
        if self._loaded:
            return True

        if not _load_ml_libs():
            raise ImportError("transformers and torch are required. Install: pip install transformers torch")

        # Try fine-tuned model first
        if os.path.exists(self.finetuned_path):
            if on_progress:
                on_progress(f"Loading fine-tuned model ({self.pair_key})...")
            self.tokenizer = _MarianTokenizer.from_pretrained(self.finetuned_path)
            self.model = _MarianMTModel.from_pretrained(self.finetuned_path)
        elif self.base_model_name:
            if on_progress:
                on_progress(f"Loading base model ({self.base_model_name})...")
            self.tokenizer = _MarianTokenizer.from_pretrained(self.base_model_name)
            self.model = _MarianMTModel.from_pretrained(self.base_model_name)
        else:
            raise ValueError(f"No model available for {self.pair_key}")

        self.model.eval()
        self._loaded = True
        if on_progress:
            on_progress(f"Model {self.pair_key} loaded.")
        return True

    def translate(self, text: str) -> str:
        """Translate text using the loaded model."""
        if not self._loaded:
            self.load()

        inputs = self.tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=512)

        with _torch.no_grad():
            outputs = self.model.generate(**inputs, max_length=512, num_beams=4)

        result = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return result

    def train(self, pairs: list, epochs: int = 3, batch_size: int = 8, on_progress=None) -> dict:
        """
        Fine-tune the model on translation pairs.

        Args:
            pairs: list of {"source_text": ..., "target_text": ...}
            epochs: number of training epochs
            batch_size: training batch size
            on_progress: callback(message: str)

        Returns: {"loss_start": float, "loss_end": float, "duration": float}
        """
        if not self._loaded:
            self.load(on_progress)

        if len(pairs) < 5:
            raise ValueError(f"Need at least 5 training pairs, got {len(pairs)}")

        if on_progress:
            on_progress(f"Training {self.pair_key} on {len(pairs)} pairs ({epochs} epochs)...")

        self.model.train()

        # Prepare data
        source_texts = [p["source_text"] for p in pairs]
        target_texts = [p["target_text"] for p in pairs]

        optimizer = _torch.optim.AdamW(self.model.parameters(), lr=2e-5, weight_decay=0.01)

        start_time = time.time()
        loss_start = None
        loss_end = None

        for epoch in range(epochs):
            epoch_loss = 0.0
            n_batches = 0

            # Simple batching
            for i in range(0, len(source_texts), batch_size):
                batch_src = source_texts[i:i + batch_size]
                batch_tgt = target_texts[i:i + batch_size]

                inputs = self.tokenizer(batch_src, return_tensors="pt", padding=True, truncation=True, max_length=512)
                labels = self.tokenizer(batch_tgt, return_tensors="pt", padding=True, truncation=True, max_length=512)

                # Replace pad token id with -100 for loss masking
                label_ids = labels["input_ids"]
                label_ids[label_ids == self.tokenizer.pad_token_id] = -100

                outputs = self.model(**inputs, labels=label_ids)
                loss = outputs.loss

                loss.backward()
                _torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()

                epoch_loss += loss.item()
                n_batches += 1

            avg_loss = epoch_loss / max(n_batches, 1)

            if epoch == 0:
                loss_start = avg_loss
            if epoch == epochs - 1:
                loss_end = avg_loss

            if on_progress:
                on_progress(f"Epoch {epoch + 1}/{epochs} - Loss: {avg_loss:.4f}")

        # Save fine-tuned model
        _ensure_dirs()
        self.model.save_pretrained(self.finetuned_path)
        self.tokenizer.save_pretrained(self.finetuned_path)

        self.model.eval()
        duration = time.time() - start_time

        # Log training session
        conn = _get_db()
        try:
            conn.execute(
                "INSERT INTO training_sessions (lang_pair, pairs_used, loss_start, loss_end, duration_seconds) VALUES (?, ?, ?, ?, ?)",
                (self.pair_key, len(pairs), loss_start, loss_end, duration)
            )
            # Mark pairs as used
            pair_ids = [p.get("id") for p in pairs if p.get("id")]
            if pair_ids:
                conn.executemany(
                    "UPDATE training_pairs SET used_in_training=1 WHERE id=?",
                    [(pid,) for pid in pair_ids]
                )
            conn.commit()
        finally:
            conn.close()

        if on_progress:
            on_progress(f"Training complete! Loss: {loss_start:.4f} -> {loss_end:.4f} ({duration:.1f}s)")

        return {"loss_start": loss_start, "loss_end": loss_end, "duration": duration}


# ═══════════════════════════════════════
#  ML Engine (integrates with Translator)
# ═══════════════════════════════════════

class MLEngine:
    """Offline ML translation engine. 4th engine for the translator system."""

    name = "ML (Offline)"
    _models = {}  # cache: "en-fa" -> MLTranslationModel
    _lock = threading.Lock()

    @classmethod
    def get_model(cls, source_lang: str, target_lang: str) -> MLTranslationModel:
        key = f"{source_lang}-{target_lang}"
        if key not in cls._models:
            with cls._lock:
                if key not in cls._models:
                    cls._models[key] = MLTranslationModel(source_lang, target_lang)
        return cls._models[key]

    @classmethod
    def translate(cls, text: str, source: str, target: str) -> str:
        """Translate using the ML model."""
        model = cls.get_model(source, target)
        model.load()
        return model.translate(text)

    @classmethod
    def is_available(cls, source: str, target: str) -> bool:
        """Check if a model exists for this language pair."""
        pair = (source, target)
        base_pair = (source.split("-")[0], target.split("-")[0])
        finetuned_path = os.path.join(MODELS_DIR, f"{source}-{target}")
        return pair in MARIAN_MODELS or base_pair in MARIAN_MODELS or os.path.exists(finetuned_path)

    @classmethod
    def get_available_pairs(cls) -> list:
        """Get list of available language pairs."""
        pairs = list(MARIAN_MODELS.keys())
        # Add any fine-tuned models
        if os.path.exists(MODELS_DIR):
            for name in os.listdir(MODELS_DIR):
                parts = name.split("-", 1)
                if len(parts) == 2:
                    pair = tuple(parts)
                    if pair not in pairs:
                        pairs.append(pair)
        return pairs


# ═══════════════════════════════════════
#  Auto-Learning Integration
# ═══════════════════════════════════════

class AutoLearner:
    """
    Intelligent learning system. Two modes:

    1. PASSIVE: Every translation from other engines is automatically saved.
    2. ACTIVE (Smart Train): Picks sentences from corpus, translates with
       another engine, collects pairs, then trains the ML model.
    """

    @staticmethod
    def collect_from_translation(source_text: str, translated_text: str,
                                  source_lang: str, target_lang: str,
                                  engine: str):
        """
        PASSIVE MODE: Called after every successful translation by other engines.
        Saves the pair for future ML training.
        """
        if engine == "ML (Offline)":
            return
        if not source_text.strip() or not translated_text.strip():
            return
        if translated_text.startswith("[Translation Error"):
            return

        add_training_pair(source_text, translated_text, source_lang, target_lang, engine)

    @staticmethod
    def collect_from_engine(source_lang: str, target_lang: str,
                            engine_name: str, texts: list,
                            translate_func, on_progress=None) -> int:
        """
        Batch-collect translations from another engine for training.
        """
        count = 0
        total = len(texts)

        for i, text in enumerate(texts):
            try:
                translated = translate_func(text, source_lang, target_lang)
                if translated and not translated.startswith("[Translation Error"):
                    add_training_pair(text, translated, source_lang, target_lang, engine_name)
                    count += 1
                if on_progress:
                    on_progress(f"Collecting [{count}/{total}]: {text[:40]}...")
            except Exception as e:
                if on_progress:
                    on_progress(f"Error on pair {i + 1}: {e}")

        if on_progress:
            on_progress(f"Collection done! {count} pairs collected.")
        return count

    @staticmethod
    def smart_train(source_lang: str, target_lang: str,
                    translate_func, engine_name: str,
                    batch_size: int = 30, epochs: int = 3,
                    categories: list = None,
                    on_progress=None) -> dict:
        """
        ACTIVE MODE - Full automated pipeline:
        1. Pick sentences from built-in corpus
        2. Translate them with the chosen engine (Google/LocalAI/API)
        3. Save as training pairs
        4. Fine-tune the ML model on ALL collected data

        This is the "talk to engines and learn" feature.
        """
        from training_corpus import get_random_batch, get_all_sentences

        if on_progress:
            on_progress("=== Smart Train Started ===")

        # Step 1: Get sentences from corpus
        if categories:
            sentences = get_random_batch(batch_size, categories)
        else:
            sentences = get_random_batch(batch_size)

        if on_progress:
            on_progress(f"Step 1/3: Selected {len(sentences)} sentences from corpus")

        # Step 2: Translate with the chosen engine
        if on_progress:
            on_progress(f"Step 2/3: Translating with {engine_name}...")

        count = AutoLearner.collect_from_engine(
            source_lang, target_lang, engine_name,
            sentences, translate_func, on_progress
        )

        if count < 5:
            msg = f"Only collected {count} pairs. Need at least 5. Check your engine connection."
            if on_progress:
                on_progress(msg)
            return {"error": msg, "pairs_collected": count}

        # Step 3: Train the ML model on ALL collected data
        if on_progress:
            on_progress(f"Step 3/3: Training ML model on all data...")

        result = AutoLearner.train_model(source_lang, target_lang, epochs, on_progress)
        result["pairs_collected"] = count

        if on_progress:
            on_progress(f"=== Smart Train Complete! Collected {count} pairs, trained {result.get('pairs_trained', '?')} total ===")

        return result

    @staticmethod
    def evaluate_quality(source_lang: str, target_lang: str,
                         reference_func, n_samples: int = 10,
                         on_progress=None) -> dict:
        """
        Test the ML model quality by comparing its output with another engine.
        Translates random sentences with both ML and reference engine,
        then computes similarity score.
        """
        from training_corpus import get_random_batch

        test_sentences = get_random_batch(n_samples)

        ml_model = MLEngine.get_model(source_lang, target_lang)
        try:
            ml_model.load()
        except Exception as e:
            return {"error": f"ML model not available: {e}", "score": 0}

        scores = []
        results = []

        for i, sent in enumerate(test_sentences):
            try:
                ml_result = ml_model.translate(sent)
                ref_result = reference_func(sent, source_lang, target_lang)

                if not ref_result or ref_result.startswith("[Translation Error"):
                    continue

                # Simple word overlap score (Jaccard similarity)
                ml_words = set(ml_result.lower().split())
                ref_words = set(ref_result.lower().split())
                if ml_words or ref_words:
                    overlap = len(ml_words & ref_words) / len(ml_words | ref_words)
                else:
                    overlap = 0.0

                scores.append(overlap)
                results.append({
                    "source": sent,
                    "ml_translation": ml_result,
                    "reference": ref_result,
                    "similarity": round(overlap, 3),
                })

                if on_progress:
                    on_progress(f"[{i+1}/{n_samples}] Score: {overlap:.1%} | {sent[:50]}...")

            except Exception as e:
                if on_progress:
                    on_progress(f"Error on sample {i+1}: {e}")

        avg_score = sum(scores) / len(scores) if scores else 0
        if on_progress:
            on_progress(f"Average quality score: {avg_score:.1%}")

        return {
            "average_score": round(avg_score, 4),
            "samples_tested": len(scores),
            "details": results,
        }

    @staticmethod
    def train_model(source_lang: str, target_lang: str,
                    epochs: int = 3, on_progress=None) -> dict:
        """
        Train the ML model on all collected pairs for this language direction.
        """
        pairs = get_training_pairs(source_lang, target_lang)
        if len(pairs) < 5:
            raise ValueError(f"Not enough training data. Need 5+, have {len(pairs)}. Use other engines first to collect data.")

        if on_progress:
            on_progress(f"Training on {len(pairs)} pairs...")

        model = MLEngine.get_model(source_lang, target_lang)
        result = model.train(pairs, epochs=epochs, on_progress=on_progress)
        result["pairs_trained"] = len(pairs)
        return result
