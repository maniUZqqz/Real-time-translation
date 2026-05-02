"""
Commercial-grade Real-Time Translator GUI.

Tabs:
1. Translate  - main text + voice translation
2. Conversation - two-way real-time conversation mode
3. History - searchable, exportable translation history
4. Settings - engine config, glossary, preferences
"""

import threading
import tkinter as tk
from tkinter import filedialog
import customtkinter as ctk
import numpy as np

import config
from engine import Transcriber, Translator, TTS, detect_language, LocalAIEngine, APIEngine
from recorder import AudioRecorder
from settings import Settings
from history import History
from clipboard_monitor import ClipboardMonitor, GlobalHotkey


class TranslatorApp(ctk.CTk):
    def __init__(self):
        super().__init__()

        Settings.load()

        self.title("Real-Time Translator Pro")
        self.geometry(f"{config.WINDOW_WIDTH}x{config.WINDOW_HEIGHT}")
        self.minsize(850, 650)

        ctk.set_appearance_mode(Settings.get("theme", "dark"))
        ctk.set_default_color_theme("blue")

        # State
        self.source_lang = Settings.get("source_lang")
        self.target_lang = Settings.get("target_lang")
        self.is_recording = False
        self.is_conv_recording = False
        self.auto_speak = tk.BooleanVar(value=Settings.get("auto_speak"))
        self.male_voice = tk.BooleanVar(value=Settings.get("male_voice"))
        self.is_speaking = False
        self.auto_detect = tk.BooleanVar(value=Settings.get("auto_detect"))
        self.clipboard_enabled = tk.BooleanVar(value=False)

        # Language lists (add Auto Detect at top)
        self.lang_codes = ["auto"] + list(config.LANGUAGES.keys())
        self.lang_names = ["Auto Detect"] + [config.LANGUAGES[c][0] for c in config.LANGUAGES]

        self.target_lang_codes = list(config.LANGUAGES.keys())
        self.target_lang_names = [config.LANGUAGES[c][0] for c in config.LANGUAGES]

        # Engine
        self.engine_names_map = {
            "google": "Google Translate",
            "local_ai": "Local AI (Ollama)",
            "api_ai": "AI API (Remote)",
            "ml_offline": "ML Offline",
        }
        self.engine_keys = list(self.engine_names_map.keys())
        self.engine_display = list(self.engine_names_map.values())
        Translator.set_engine(Settings.get("engine", "google"))
        TTS.set_gender(Settings.get("male_voice", False))

        # Components
        self.transcriber = Transcriber.get_instance()
        self.recorder = AudioRecorder(
            on_speech_segment=self._on_speech_segment,
            on_status=self._on_recorder_status,
        )
        self.conv_recorder = None
        self.clipboard_monitor = ClipboardMonitor(self, on_new_text=self._on_clipboard_text)
        self.global_hotkey = GlobalHotkey(on_hotkey=self._on_global_hotkey)

        self._build_ui()
        self._load_model_async()
        self._load_history()

        # Start global hotkey
        self.global_hotkey.start()

        # Save on close
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _on_close(self):
        Settings.set_many({
            "source_lang": self.source_lang,
            "target_lang": self.target_lang,
            "auto_speak": self.auto_speak.get(),
            "male_voice": self.male_voice.get(),
            "auto_detect": self.auto_detect.get(),
        })
        if self.is_recording:
            self.recorder.stop()
        self.clipboard_monitor.stop()
        self.global_hotkey.stop()
        self.destroy()

    # ═══════════════════════════════════════
    #  BUILD UI
    # ═══════════════════════════════════════

    def _build_ui(self):
        # ── Top status bar ──
        top = ctk.CTkFrame(self, height=40, fg_color="transparent")
        top.pack(fill="x", padx=15, pady=(10, 0))

        ctk.CTkLabel(top, text="Real-Time Translator Pro",
                     font=ctk.CTkFont(size=20, weight="bold")).pack(side="left")

        self.status_label = ctk.CTkLabel(top, text="Loading...",
                                         font=ctk.CTkFont(size=12), text_color="gray")
        self.status_label.pack(side="right")

        # ── Tab View ──
        self.tabs = ctk.CTkTabview(self, width=config.WINDOW_WIDTH - 30)
        self.tabs.pack(fill="both", expand=True, padx=15, pady=10)

        self._build_translate_tab()
        self._build_conversation_tab()
        self._build_history_tab()
        self._build_ml_tab()
        self._build_settings_tab()

    # ─────────────────────────────────────
    #  TAB 1: TRANSLATE
    # ─────────────────────────────────────

    def _build_translate_tab(self):
        tab = self.tabs.add("Translate")

        # Engine + Language bar
        bar = ctk.CTkFrame(tab, fg_color="transparent")
        bar.pack(fill="x", pady=(5, 8))

        # Engine selector
        ctk.CTkLabel(bar, text="Engine:", font=ctk.CTkFont(size=12, weight="bold")).pack(side="left")
        self.engine_menu = ctk.CTkComboBox(
            bar, values=self.engine_display, width=180,
            command=self._on_engine_change, font=ctk.CTkFont(size=12),
        )
        self.engine_menu.set(self.engine_names_map.get(Translator.current_engine, "Google Translate"))
        self.engine_menu.pack(side="left", padx=(5, 15))

        # Source lang
        ctk.CTkLabel(bar, text="From:", font=ctk.CTkFont(size=12)).pack(side="left")
        self.src_lang_menu = ctk.CTkComboBox(
            bar, values=self.lang_names, width=145,
            command=self._on_source_lang_change, font=ctk.CTkFont(size=12),
        )
        src_display = "Auto Detect" if self.source_lang == "auto" else config.LANGUAGES.get(self.source_lang, ("",))[0]
        self.src_lang_menu.set(src_display)
        self.src_lang_menu.pack(side="left", padx=4)

        # Swap
        ctk.CTkButton(bar, text="<=>", width=45, font=ctk.CTkFont(size=14, weight="bold"),
                      command=self._swap_languages).pack(side="left", padx=6)

        # Target lang
        ctk.CTkLabel(bar, text="To:", font=ctk.CTkFont(size=12)).pack(side="left")
        self.tgt_lang_menu = ctk.CTkComboBox(
            bar, values=self.target_lang_names, width=145,
            command=self._on_target_lang_change, font=ctk.CTkFont(size=12),
        )
        self.tgt_lang_menu.set(config.LANGUAGES[self.target_lang][0])
        self.tgt_lang_menu.pack(side="left", padx=4)

        # Options
        ctk.CTkCheckBox(bar, text="Male", variable=self.male_voice,
                        font=ctk.CTkFont(size=11), command=self._on_gender_change,
                        width=60).pack(side="right", padx=3)
        ctk.CTkCheckBox(bar, text="Auto Speak", variable=self.auto_speak,
                        font=ctk.CTkFont(size=11), width=95).pack(side="right", padx=3)

        # ── Two-pane text area ──
        panes = ctk.CTkFrame(tab, fg_color="transparent")
        panes.pack(fill="both", expand=True, pady=5)
        panes.grid_columnconfigure(0, weight=1)
        panes.grid_columnconfigure(1, weight=1)
        panes.grid_rowconfigure(0, weight=1)

        # Source pane
        sp = ctk.CTkFrame(panes)
        sp.grid(row=0, column=0, sticky="nsew", padx=(0, 4))
        sp.grid_rowconfigure(1, weight=1)
        sp.grid_columnconfigure(0, weight=1)

        sh = ctk.CTkFrame(sp, fg_color="transparent")
        sh.grid(row=0, column=0, sticky="ew", padx=8, pady=(8, 3))
        ctk.CTkLabel(sh, text="Source", font=ctk.CTkFont(size=13, weight="bold")).pack(side="left")
        self.src_detected_label = ctk.CTkLabel(sh, text="", font=ctk.CTkFont(size=10), text_color="gray")
        self.src_detected_label.pack(side="left", padx=8)
        ctk.CTkButton(sh, text="Play", width=45, height=28, command=lambda: self._speak_text("source")).pack(side="right")
        ctk.CTkButton(sh, text="Clear", width=45, height=28, fg_color="gray30", command=self._clear_source).pack(side="right", padx=4)

        self.source_text = ctk.CTkTextbox(sp, font=ctk.CTkFont(family=config.FONT_FAMILY, size=Settings.get("font_size")), wrap="word")
        self.source_text.grid(row=1, column=0, sticky="nsew", padx=8, pady=(0, 8))

        # Target pane
        tp = ctk.CTkFrame(panes)
        tp.grid(row=0, column=1, sticky="nsew", padx=(4, 0))
        tp.grid_rowconfigure(1, weight=1)
        tp.grid_columnconfigure(0, weight=1)

        th = ctk.CTkFrame(tp, fg_color="transparent")
        th.grid(row=0, column=0, sticky="ew", padx=8, pady=(8, 3))
        ctk.CTkLabel(th, text="Translation", font=ctk.CTkFont(size=13, weight="bold")).pack(side="left")
        self.engine_badge = ctk.CTkLabel(th, text="", font=ctk.CTkFont(size=10), text_color="#3498db")
        self.engine_badge.pack(side="left", padx=8)
        ctk.CTkButton(th, text="Play", width=45, height=28, command=lambda: self._speak_text("target")).pack(side="right")
        ctk.CTkButton(th, text="Copy", width=45, height=28, fg_color="gray30", command=self._copy_translation).pack(side="right", padx=4)

        self.target_text = ctk.CTkTextbox(tp, font=ctk.CTkFont(family=config.FONT_FAMILY, size=Settings.get("font_size")), wrap="word", state="disabled")
        self.target_text.grid(row=1, column=0, sticky="nsew", padx=8, pady=(0, 8))

        # ── Bottom controls ──
        bottom = ctk.CTkFrame(tab, fg_color="transparent")
        bottom.pack(fill="x", pady=(5, 5))

        self.record_btn = ctk.CTkButton(
            bottom, text="Start Recording", height=45, width=180,
            font=ctk.CTkFont(size=15, weight="bold"),
            fg_color="#c0392b", hover_color="#e74c3c",
            command=self._toggle_recording, state="disabled",
        )
        self.record_btn.pack(side="left", padx=(0, 8))

        ctk.CTkButton(
            bottom, text="Translate Text", height=45, width=160,
            font=ctk.CTkFont(size=15, weight="bold"),
            command=self._translate_text_input,
        ).pack(side="left", padx=4)

        # Clipboard monitor toggle
        self.clip_btn = ctk.CTkButton(
            bottom, text="Clipboard: OFF", height=45, width=140,
            font=ctk.CTkFont(size=13), fg_color="gray30",
            command=self._toggle_clipboard,
        )
        self.clip_btn.pack(side="left", padx=8)

        self.rec_indicator = ctk.CTkLabel(bottom, text="", font=ctk.CTkFont(size=12), text_color="#e74c3c")
        self.rec_indicator.pack(side="left", padx=10)

        hotkey_label = ctk.CTkLabel(bottom, text="Ctrl+Shift+T: translate clipboard",
                                     font=ctk.CTkFont(size=10), text_color="gray")
        hotkey_label.pack(side="right")

        # Keyboard shortcuts
        self.bind("<Control-Return>", lambda e: self._translate_text_input())
        self.bind("<Control-r>", lambda e: self._toggle_recording())

    # ─────────────────────────────────────
    #  TAB 2: CONVERSATION
    # ─────────────────────────────────────

    def _build_conversation_tab(self):
        tab = self.tabs.add("Conversation")

        # Top bar: language selection
        top = ctk.CTkFrame(tab, fg_color="transparent")
        top.pack(fill="x", padx=10, pady=(8, 5))

        # Person 1 (left side)
        self.conv_p1_frame = ctk.CTkFrame(top, fg_color="#1a3a5c", corner_radius=10)
        self.conv_p1_frame.pack(side="left", padx=(0, 10))

        ctk.CTkLabel(self.conv_p1_frame, text="Person 1", font=ctk.CTkFont(size=12, weight="bold")).pack(side="left", padx=(10, 5))
        self.conv_lang1_menu = ctk.CTkComboBox(
            self.conv_p1_frame, values=self.target_lang_names, width=130, font=ctk.CTkFont(size=12),
        )
        self.conv_lang1_menu.set("English")
        self.conv_lang1_menu.pack(side="left", padx=(0, 10), pady=5)

        # Speed indicator
        self.conv_speed_label = ctk.CTkLabel(top, text="Fast Mode", font=ctk.CTkFont(size=11, weight="bold"), text_color="#2ecc71")
        self.conv_speed_label.pack(side="left", padx=15)

        # Person 2 (right side)
        self.conv_p2_frame = ctk.CTkFrame(top, fg_color="#5c1a3a", corner_radius=10)
        self.conv_p2_frame.pack(side="right", padx=(10, 0))

        ctk.CTkLabel(self.conv_p2_frame, text="Person 2", font=ctk.CTkFont(size=12, weight="bold")).pack(side="left", padx=(10, 5))
        self.conv_lang2_menu = ctk.CTkComboBox(
            self.conv_p2_frame, values=self.target_lang_names, width=130, font=ctk.CTkFont(size=12),
        )
        self.conv_lang2_menu.set(config.LANGUAGES.get("fa", ("فارسی",))[0])
        self.conv_lang2_menu.pack(side="left", padx=(0, 10), pady=5)

        # ── Split view: two panes for each person ──
        split = ctk.CTkFrame(tab, fg_color="transparent")
        split.pack(fill="both", expand=True, padx=10, pady=5)
        split.grid_columnconfigure(0, weight=1)
        split.grid_columnconfigure(1, weight=1)
        split.grid_rowconfigure(0, weight=1)

        # Person 1 pane (English)
        p1_pane = ctk.CTkFrame(split, fg_color="#0d1f33", border_width=1, border_color="#1a3a5c")
        p1_pane.grid(row=0, column=0, sticky="nsew", padx=(0, 4))
        p1_pane.grid_rowconfigure(1, weight=1)
        p1_pane.grid_columnconfigure(0, weight=1)

        self.conv_p1_header = ctk.CTkLabel(p1_pane, text="Waiting...",
                                            font=ctk.CTkFont(size=11), text_color="#5dade2")
        self.conv_p1_header.grid(row=0, column=0, sticky="ew", padx=8, pady=(5, 0))

        self.conv_p1_text = ctk.CTkTextbox(p1_pane, font=ctk.CTkFont(family=config.FONT_FAMILY, size=16),
                                            wrap="word", state="disabled", fg_color="#0d1f33")
        self.conv_p1_text.grid(row=1, column=0, sticky="nsew", padx=8, pady=(2, 8))

        # Person 2 pane (Persian)
        p2_pane = ctk.CTkFrame(split, fg_color="#330d1f", border_width=1, border_color="#5c1a3a")
        p2_pane.grid(row=0, column=1, sticky="nsew", padx=(4, 0))
        p2_pane.grid_rowconfigure(1, weight=1)
        p2_pane.grid_columnconfigure(0, weight=1)

        self.conv_p2_header = ctk.CTkLabel(p2_pane, text="Waiting...",
                                            font=ctk.CTkFont(size=11), text_color="#e74c8b")
        self.conv_p2_header.grid(row=0, column=0, sticky="ew", padx=8, pady=(5, 0))

        self.conv_p2_text = ctk.CTkTextbox(p2_pane, font=ctk.CTkFont(family=config.FONT_FAMILY, size=16),
                                            wrap="word", state="disabled", fg_color="#330d1f")
        self.conv_p2_text.grid(row=1, column=0, sticky="nsew", padx=8, pady=(2, 8))

        # ── Bottom controls ──
        bottom = ctk.CTkFrame(tab, fg_color="transparent")
        bottom.pack(fill="x", padx=10, pady=(5, 10))

        self.conv_record_btn = ctk.CTkButton(
            bottom, text="Start Conversation", height=55, width=250,
            font=ctk.CTkFont(size=18, weight="bold"),
            fg_color="#2980b9", hover_color="#3498db",
            command=self._toggle_conversation, state="disabled",
        )
        self.conv_record_btn.pack(side="left", padx=(0, 10))

        self.conv_status = ctk.CTkLabel(bottom, text="", font=ctk.CTkFont(size=13), text_color="#f39c12")
        self.conv_status.pack(side="left", padx=10)

        btn_frame = ctk.CTkFrame(bottom, fg_color="transparent")
        btn_frame.pack(side="right")

        ctk.CTkButton(btn_frame, text="Export", height=35, width=80,
                      fg_color="gray30", command=self._export_conv_log).pack(side="right", padx=5)

        ctk.CTkButton(btn_frame, text="Clear", height=35, width=80,
                      fg_color="gray30", command=self._clear_conv_log).pack(side="right")

    # ─────────────────────────────────────
    #  TAB 3: HISTORY
    # ─────────────────────────────────────

    def _build_history_tab(self):
        tab = self.tabs.add("History")

        # Search bar
        search_bar = ctk.CTkFrame(tab, fg_color="transparent")
        search_bar.pack(fill="x", padx=10, pady=(10, 5))

        self.history_search = ctk.CTkEntry(search_bar, placeholder_text="Search translations...",
                                            width=400, font=ctk.CTkFont(size=13))
        self.history_search.pack(side="left", padx=(0, 8))
        self.history_search.bind("<Return>", lambda e: self._search_history())

        ctk.CTkButton(search_bar, text="Search", width=80, command=self._search_history).pack(side="left", padx=4)
        ctk.CTkButton(search_bar, text="Refresh", width=80, fg_color="gray30",
                      command=self._load_history).pack(side="left", padx=4)

        # Stats
        self.history_stats = ctk.CTkLabel(search_bar, text="", font=ctk.CTkFont(size=11), text_color="gray")
        self.history_stats.pack(side="right")

        # History list
        self.history_list = ctk.CTkTextbox(
            tab, font=ctk.CTkFont(family=config.FONT_FAMILY, size=12),
            wrap="word", state="disabled",
        )
        self.history_list.pack(fill="both", expand=True, padx=10, pady=5)

        # Export bar
        export_bar = ctk.CTkFrame(tab, fg_color="transparent")
        export_bar.pack(fill="x", padx=10, pady=(5, 10))

        ctk.CTkButton(export_bar, text="Export TXT", width=100, command=lambda: self._export_history("txt")).pack(side="left", padx=4)
        ctk.CTkButton(export_bar, text="Export CSV", width=100, command=lambda: self._export_history("csv")).pack(side="left", padx=4)
        ctk.CTkButton(export_bar, text="Clear All History", width=140, fg_color="#c0392b", hover_color="#e74c3c",
                      command=self._clear_history_db).pack(side="right")

    # ─────────────────────────────────────
    #  TAB 4: ML TRAINING
    # ─────────────────────────────────────

    def _build_ml_tab(self):
        tab = self.tabs.add("ML Training")

        ctk.CTkLabel(tab, text="Offline ML Engine - Self-Learning Translator",
                     font=ctk.CTkFont(size=16, weight="bold")).pack(anchor="w", padx=10, pady=(10, 2))
        ctk.CTkLabel(tab, text="Learns from other engines. The more you use it, the smarter it gets. Can also train on-demand.",
                     font=ctk.CTkFont(size=12), text_color="gray").pack(anchor="w", padx=10, pady=(0, 8))

        scroll = ctk.CTkScrollableFrame(tab)
        scroll.pack(fill="both", expand=True, padx=5, pady=5)

        # ── Stats ──
        sf = ctk.CTkFrame(scroll)
        sf.pack(fill="x", padx=10, pady=5)
        ctk.CTkLabel(sf, text="Learning Progress", font=ctk.CTkFont(size=14, weight="bold")).pack(anchor="w", padx=10, pady=(10, 3))
        self.ml_stats_label = ctk.CTkLabel(sf, text="Loading...", font=ctk.CTkFont(size=12), text_color="gray", wraplength=700)
        self.ml_stats_label.pack(anchor="w", padx=10, pady=(0, 5))
        ctk.CTkButton(sf, text="Refresh", width=90, fg_color="gray30", command=self._refresh_ml_stats).pack(anchor="w", padx=10, pady=(0, 10))

        # ── Common settings bar (shared by Smart Train and Manual) ──
        lang_frame = ctk.CTkFrame(scroll)
        lang_frame.pack(fill="x", padx=10, pady=5)
        ctk.CTkLabel(lang_frame, text="Language & Engine", font=ctk.CTkFont(size=14, weight="bold")).pack(anchor="w", padx=10, pady=(10, 5))

        lf = ctk.CTkFrame(lang_frame, fg_color="transparent")
        lf.pack(fill="x", padx=10, pady=5)

        ctk.CTkLabel(lf, text="From:").pack(side="left")
        self.ml_src_lang = ctk.CTkComboBox(lf, values=self.target_lang_names, width=130, font=ctk.CTkFont(size=12))
        self.ml_src_lang.set("English")
        self.ml_src_lang.pack(side="left", padx=5)

        ctk.CTkLabel(lf, text="To:").pack(side="left", padx=(10, 0))
        self.ml_tgt_lang = ctk.CTkComboBox(lf, values=self.target_lang_names, width=130, font=ctk.CTkFont(size=12))
        self.ml_tgt_lang.set(config.LANGUAGES.get("fa", ("فارسی",))[0])
        self.ml_tgt_lang.pack(side="left", padx=5)

        ctk.CTkLabel(lf, text="Teacher Engine:").pack(side="left", padx=(10, 0))
        self.ml_collect_engine = ctk.CTkComboBox(lf, values=["Google Translate", "Local AI (Ollama)", "AI API (Remote)"],
                                                  width=170, font=ctk.CTkFont(size=12))
        self.ml_collect_engine.set("Google Translate")
        self.ml_collect_engine.pack(side="left", padx=5)

        ctk.CTkLabel(lf, text="Epochs:").pack(side="left", padx=(10, 0))
        self.ml_epochs = ctk.CTkComboBox(lf, values=["1", "2", "3", "5", "10"], width=70, font=ctk.CTkFont(size=12))
        self.ml_epochs.set("3")
        self.ml_epochs.pack(side="left", padx=5)

        # ═══ SMART TRAIN (One-Click) ═══
        smart_frame = ctk.CTkFrame(scroll, border_width=2, border_color="#27ae60")
        smart_frame.pack(fill="x", padx=10, pady=8)

        ctk.CTkLabel(smart_frame, text="Smart Train (Recommended)",
                     font=ctk.CTkFont(size=14, weight="bold")).pack(anchor="w", padx=10, pady=(10, 2))
        ctk.CTkLabel(smart_frame, text="One click: picks sentences from built-in corpus -> translates with teacher engine -> trains ML model.",
                     font=ctk.CTkFont(size=11), text_color="gray").pack(anchor="w", padx=10, pady=(0, 5))

        sf2 = ctk.CTkFrame(smart_frame, fg_color="transparent")
        sf2.pack(fill="x", padx=10, pady=5)

        ctk.CTkLabel(sf2, text="Sentences:").pack(side="left")
        self.ml_batch_size = ctk.CTkComboBox(sf2, values=["10", "20", "30", "50", "100"], width=70, font=ctk.CTkFont(size=12))
        self.ml_batch_size.set("30")
        self.ml_batch_size.pack(side="left", padx=5)

        ctk.CTkLabel(sf2, text="Topics:").pack(side="left", padx=(10, 0))
        from training_corpus import get_category_display_names
        cat_names = get_category_display_names()
        self.ml_categories = ctk.CTkComboBox(sf2, values=["All Topics"] + list(cat_names.values()), width=200, font=ctk.CTkFont(size=12))
        self.ml_categories.set("All Topics")
        self.ml_categories.pack(side="left", padx=5)

        ctk.CTkButton(sf2, text="Smart Train",
                      font=ctk.CTkFont(size=14, weight="bold"),
                      width=160, height=38,
                      fg_color="#27ae60", hover_color="#2ecc71",
                      command=self._smart_train).pack(side="left", padx=15)

        self.ml_smart_status = ctk.CTkLabel(smart_frame, text="", font=ctk.CTkFont(size=12), wraplength=700)
        self.ml_smart_status.pack(anchor="w", padx=10, pady=(0, 10))

        # ═══ MANUAL COLLECT ═══
        manual_frame = ctk.CTkFrame(scroll)
        manual_frame.pack(fill="x", padx=10, pady=5)

        ctk.CTkLabel(manual_frame, text="Manual Collect (Custom Texts)",
                     font=ctk.CTkFont(size=14, weight="bold")).pack(anchor="w", padx=10, pady=(10, 2))
        ctk.CTkLabel(manual_frame, text="Enter your own texts to translate and add to training data.",
                     font=ctk.CTkFont(size=11), text_color="gray").pack(anchor="w", padx=10, pady=(0, 5))

        self.ml_sample_texts = ctk.CTkTextbox(manual_frame, height=100, font=ctk.CTkFont(size=12))
        self.ml_sample_texts.pack(fill="x", padx=10, pady=5)
        self.ml_sample_texts.insert("1.0", "Enter custom sentences here, one per line...")

        mf = ctk.CTkFrame(manual_frame, fg_color="transparent")
        mf.pack(fill="x", padx=10, pady=5)

        ctk.CTkButton(mf, text="Collect & Translate", width=160,
                      fg_color="#2980b9", hover_color="#3498db",
                      command=self._collect_training_data).pack(side="left")

        ctk.CTkButton(mf, text="Train on Collected Data", width=180,
                      fg_color="#8e44ad", hover_color="#9b59b6",
                      command=self._start_ml_training).pack(side="left", padx=10)

        self.ml_collect_status = ctk.CTkLabel(mf, text="", font=ctk.CTkFont(size=11))
        self.ml_collect_status.pack(side="left", padx=10)

        # ═══ QUALITY TEST ═══
        quality_frame = ctk.CTkFrame(scroll)
        quality_frame.pack(fill="x", padx=10, pady=5)

        ctk.CTkLabel(quality_frame, text="Quality Test",
                     font=ctk.CTkFont(size=14, weight="bold")).pack(anchor="w", padx=10, pady=(10, 2))
        ctk.CTkLabel(quality_frame, text="Compare ML model output with teacher engine. See how much the model has learned.",
                     font=ctk.CTkFont(size=11), text_color="gray").pack(anchor="w", padx=10, pady=(0, 5))

        qf = ctk.CTkFrame(quality_frame, fg_color="transparent")
        qf.pack(fill="x", padx=10, pady=5)

        ctk.CTkButton(qf, text="Run Quality Test", width=150,
                      fg_color="#e67e22", hover_color="#f39c12",
                      command=self._test_ml_quality).pack(side="left")

        self.ml_quality_label = ctk.CTkLabel(qf, text="", font=ctk.CTkFont(size=12))
        self.ml_quality_label.pack(side="left", padx=15)

        # ═══ LOG ═══
        log_frame = ctk.CTkFrame(scroll)
        log_frame.pack(fill="x", padx=10, pady=5)

        ctk.CTkLabel(log_frame, text="Activity Log", font=ctk.CTkFont(size=14, weight="bold")).pack(anchor="w", padx=10, pady=(10, 5))
        self.ml_log = ctk.CTkTextbox(log_frame, height=150, font=ctk.CTkFont(size=11), state="disabled")
        self.ml_log.pack(fill="x", padx=10, pady=(0, 10))

        self._refresh_ml_stats()

    # ── ML helper: get language codes from combo boxes ──

    def _get_ml_lang_codes(self):
        src_name = self.ml_src_lang.get()
        tgt_name = self.ml_tgt_lang.get()
        src_idx = self.target_lang_names.index(src_name)
        tgt_idx = self.target_lang_names.index(tgt_name)
        return self.target_lang_codes[src_idx], self.target_lang_codes[tgt_idx]

    def _get_ml_engine_key(self):
        engine_map = {"Google Translate": "google", "Local AI (Ollama)": "local_ai", "AI API (Remote)": "api_ai"}
        return engine_map.get(self.ml_collect_engine.get(), "google")

    # ── ML Stats ──

    def _refresh_ml_stats(self):
        try:
            from ml_engine import get_training_stats
            stats = get_training_stats()
            lines = [f"Total training pairs: {stats['total_pairs']}"]
            if stats["by_pair"]:
                lines.append("Pairs by direction: " + ", ".join(f"{k}: {v}" for k, v in stats["by_pair"].items()))
            if stats["recent_sessions"]:
                last = stats["recent_sessions"][0]
                loss = last.get('loss_end')
                loss_str = f"{loss:.4f}" if loss else "N/A"
                lines.append(f"Last training: {last['lang_pair']} | {last['pairs_used']} pairs | Loss: {loss_str} | {last['created_at'][:16]}")
            self.ml_stats_label.configure(text="\n".join(lines))
        except Exception as e:
            self.ml_stats_label.configure(text=f"Error loading stats: {e}")

    # ── Smart Train (one-click) ──

    def _smart_train(self):
        src_code, tgt_code = self._get_ml_lang_codes()
        engine_key = self._get_ml_engine_key()
        batch_size = int(self.ml_batch_size.get())
        epochs = int(self.ml_epochs.get())

        # Get selected category
        from training_corpus import get_category_display_names
        cat_names = get_category_display_names()
        selected = self.ml_categories.get()
        categories = None
        if selected != "All Topics":
            for key, name in cat_names.items():
                if name == selected:
                    categories = [key]
                    break

        self.ml_smart_status.configure(text="Smart Train starting...", text_color="#f39c12")
        self._ml_log(f"Smart Train: {src_code}->{tgt_code}, {batch_size} sentences, {epochs} epochs")

        def _run():
            from ml_engine import AutoLearner

            old_engine = Translator.current_engine
            Translator.set_engine(engine_key)
            engine_display = Translator.get_engine_name()

            def _progress(msg):
                self.after(0, lambda: self.ml_smart_status.configure(text=msg))
                self.after(0, lambda: self._ml_log(msg))

            try:
                result = AutoLearner.smart_train(
                    src_code, tgt_code,
                    Translator.translate, engine_display,
                    batch_size=batch_size, epochs=epochs,
                    categories=categories,
                    on_progress=_progress,
                )

                def _done():
                    if "error" in result:
                        self.ml_smart_status.configure(text=result["error"], text_color="#e74c3c")
                    else:
                        msg = (f"Done! Collected {result.get('pairs_collected', '?')} pairs, "
                               f"trained on {result.get('pairs_trained', '?')} total. "
                               f"Loss: {result.get('loss_start', 0):.4f} -> {result.get('loss_end', 0):.4f}")
                        self.ml_smart_status.configure(text=msg, text_color="#2ecc71")
                        self._ml_log(msg)
                    self._refresh_ml_stats()

                self.after(0, _done)
            except Exception as e:
                self.after(0, lambda: self.ml_smart_status.configure(text=f"Error: {e}", text_color="#e74c3c"))
                self.after(0, lambda: self._ml_log(f"Error: {e}"))
            finally:
                Translator.set_engine(old_engine)

        threading.Thread(target=_run, daemon=True).start()

    # ── Manual Collect ──

    def _collect_training_data(self):
        texts = self.ml_sample_texts.get("1.0", "end-1c").strip().split("\n")
        texts = [t.strip() for t in texts if t.strip()]
        if not texts:
            self.ml_collect_status.configure(text="Enter some texts first!", text_color="#e74c3c")
            return

        src_code, tgt_code = self._get_ml_lang_codes()
        engine_key = self._get_ml_engine_key()

        self.ml_collect_status.configure(text="Collecting...", text_color="#f39c12")

        def _run():
            from ml_engine import AutoLearner
            old_engine = Translator.current_engine
            Translator.set_engine(engine_key)

            def _progress(msg):
                self.after(0, lambda: self.ml_collect_status.configure(text=msg))
                self.after(0, lambda: self._ml_log(msg))

            count = AutoLearner.collect_from_engine(
                src_code, tgt_code, Translator.get_engine_name(),
                texts, Translator.translate, on_progress=_progress
            )

            Translator.set_engine(old_engine)

            def _done():
                self.ml_collect_status.configure(text=f"Done! {count} pairs collected.", text_color="#2ecc71")
                self._refresh_ml_stats()

            self.after(0, _done)

        threading.Thread(target=_run, daemon=True).start()

    # ── Manual Train ──

    def _start_ml_training(self):
        src_code, tgt_code = self._get_ml_lang_codes()
        epochs = int(self.ml_epochs.get())

        self.ml_collect_status.configure(text="Training...", text_color="#f39c12")
        self._ml_log("Manual training started...")

        def _run():
            from ml_engine import AutoLearner
            try:
                def _progress(msg):
                    self.after(0, lambda: self.ml_collect_status.configure(text=msg))
                    self.after(0, lambda: self._ml_log(msg))

                result = AutoLearner.train_model(src_code, tgt_code, epochs=epochs, on_progress=_progress)

                def _done():
                    msg = f"Training done! Loss: {result['loss_start']:.4f} -> {result['loss_end']:.4f} ({result['duration']:.1f}s)"
                    self.ml_collect_status.configure(text=msg, text_color="#2ecc71")
                    self._ml_log(msg)
                    self._refresh_ml_stats()

                self.after(0, _done)
            except Exception as e:
                self.after(0, lambda: self.ml_collect_status.configure(text=f"Error: {e}", text_color="#e74c3c"))
                self.after(0, lambda: self._ml_log(f"Error: {e}"))

        threading.Thread(target=_run, daemon=True).start()

    # ── Quality Test ──

    def _test_ml_quality(self):
        src_code, tgt_code = self._get_ml_lang_codes()
        engine_key = self._get_ml_engine_key()

        self.ml_quality_label.configure(text="Testing...", text_color="#f39c12")
        self._ml_log("Quality test started...")

        def _run():
            from ml_engine import AutoLearner
            old_engine = Translator.current_engine
            Translator.set_engine(engine_key)

            def _progress(msg):
                self.after(0, lambda: self._ml_log(msg))

            try:
                result = AutoLearner.evaluate_quality(
                    src_code, tgt_code,
                    Translator.translate,
                    n_samples=10,
                    on_progress=_progress,
                )

                Translator.set_engine(old_engine)

                def _done():
                    if "error" in result:
                        self.ml_quality_label.configure(text=result["error"], text_color="#e74c3c")
                    else:
                        score = result["average_score"]
                        color = "#2ecc71" if score > 0.5 else "#f39c12" if score > 0.3 else "#e74c3c"
                        self.ml_quality_label.configure(
                            text=f"Quality Score: {score:.1%} ({result['samples_tested']} samples)",
                            text_color=color
                        )
                        self._ml_log(f"Quality: {score:.1%} - {'Good' if score > 0.5 else 'Needs more training'}")
                    self._refresh_ml_stats()

                self.after(0, _done)
            except Exception as e:
                Translator.set_engine(old_engine)
                self.after(0, lambda: self.ml_quality_label.configure(text=f"Error: {e}", text_color="#e74c3c"))

        threading.Thread(target=_run, daemon=True).start()

    # ── Log ──

    def _ml_log(self, msg):
        from datetime import datetime
        self.ml_log.configure(state="normal")
        self.ml_log.insert("end", f"[{datetime.now().strftime('%H:%M:%S')}] {msg}\n")
        self.ml_log.see("end")
        self.ml_log.configure(state="disabled")

    # ─────────────────────────────────────
    #  TAB 5: SETTINGS
    # ─────────────────────────────────────

    def _build_settings_tab(self):
        tab = self.tabs.add("Settings")

        scroll = ctk.CTkScrollableFrame(tab)
        scroll.pack(fill="both", expand=True, padx=5, pady=5)

        # ── Local AI ──
        ctk.CTkLabel(scroll, text="Local AI (Ollama)", font=ctk.CTkFont(size=15, weight="bold")).pack(anchor="w", padx=10, pady=(10, 3))

        f1 = ctk.CTkFrame(scroll, fg_color="transparent")
        f1.pack(fill="x", padx=10, pady=2)

        ctk.CTkLabel(f1, text="URL:", width=80, anchor="e").pack(side="left")
        self.set_local_url = ctk.CTkEntry(f1, width=400, font=ctk.CTkFont(size=12))
        self.set_local_url.insert(0, Settings.get("local_ai_url"))
        self.set_local_url.pack(side="left", padx=5)

        f2 = ctk.CTkFrame(scroll, fg_color="transparent")
        f2.pack(fill="x", padx=10, pady=2)

        ctk.CTkLabel(f2, text="Model:", width=80, anchor="e").pack(side="left")
        self.set_local_model = ctk.CTkEntry(f2, width=300, font=ctk.CTkFont(size=12))
        self.set_local_model.insert(0, Settings.get("local_ai_model"))
        self.set_local_model.pack(side="left", padx=5)

        ctk.CTkLabel(f2, text="Type:").pack(side="left", padx=(15, 5))
        self.set_local_type = ctk.CTkComboBox(f2, values=["ollama", "openai_compatible"], width=160)
        self.set_local_type.set(Settings.get("local_ai_type"))
        self.set_local_type.pack(side="left")

        ctk.CTkButton(scroll, text="Test Local AI", width=120, command=self._test_local).pack(anchor="w", padx=10, pady=5)
        self.local_test_label = ctk.CTkLabel(scroll, text="", font=ctk.CTkFont(size=11))
        self.local_test_label.pack(anchor="w", padx=10)

        # ── Remote API ──
        ctk.CTkLabel(scroll, text="AI API (Remote)", font=ctk.CTkFont(size=15, weight="bold")).pack(anchor="w", padx=10, pady=(20, 3))

        for label_text, attr, placeholder, show_char in [
            ("Base URL:", "set_api_url", "https://api.openai.com/v1", None),
            ("API Key:", "set_api_key", "sk-...", "*"),
            ("Model:", "set_api_model", "gpt-4o / claude-sonnet-4-20250514 / deepseek-chat", None),
        ]:
            f = ctk.CTkFrame(scroll, fg_color="transparent")
            f.pack(fill="x", padx=10, pady=2)
            ctk.CTkLabel(f, text=label_text, width=80, anchor="e").pack(side="left")
            entry = ctk.CTkEntry(f, width=450, font=ctk.CTkFont(size=12),
                                 placeholder_text=placeholder, show=show_char or "")
            key_map = {"set_api_url": "api_ai_base_url", "set_api_key": "api_ai_key", "set_api_model": "api_ai_model"}
            val = Settings.get(key_map.get(attr, ""))
            if val:
                entry.insert(0, val)
            entry.pack(side="left", padx=5)
            setattr(self, attr, entry)

        ctk.CTkButton(scroll, text="Test API", width=120, command=self._test_api).pack(anchor="w", padx=10, pady=5)
        self.api_test_label = ctk.CTkLabel(scroll, text="", font=ctk.CTkFont(size=11))
        self.api_test_label.pack(anchor="w", padx=10)

        # ── Whisper Model ──
        ctk.CTkLabel(scroll, text="Speech Recognition", font=ctk.CTkFont(size=15, weight="bold")).pack(anchor="w", padx=10, pady=(20, 3))

        wf = ctk.CTkFrame(scroll, fg_color="transparent")
        wf.pack(fill="x", padx=10, pady=2)
        ctk.CTkLabel(wf, text="Whisper Model:", width=110, anchor="e").pack(side="left")
        self.set_whisper = ctk.CTkComboBox(wf, values=["tiny", "base", "small", "medium", "large-v3"], width=160)
        self.set_whisper.set(Settings.get("whisper_model"))
        self.set_whisper.pack(side="left", padx=5)
        ctk.CTkLabel(wf, text="(restart required)", font=ctk.CTkFont(size=10), text_color="gray").pack(side="left", padx=5)

        # ── Glossary ──
        ctk.CTkLabel(scroll, text="Custom Glossary", font=ctk.CTkFont(size=15, weight="bold")).pack(anchor="w", padx=10, pady=(20, 3))
        ctk.CTkLabel(scroll, text="Add custom term translations (applied before engine translates).",
                     font=ctk.CTkFont(size=11), text_color="gray").pack(anchor="w", padx=10)

        gf = ctk.CTkFrame(scroll, fg_color="transparent")
        gf.pack(fill="x", padx=10, pady=5)

        ctk.CTkLabel(gf, text="Term:").pack(side="left")
        self.gloss_term = ctk.CTkEntry(gf, width=180, font=ctk.CTkFont(size=12))
        self.gloss_term.pack(side="left", padx=5)

        ctk.CTkLabel(gf, text="Translation:").pack(side="left", padx=(10, 0))
        self.gloss_trans = ctk.CTkEntry(gf, width=180, font=ctk.CTkFont(size=12))
        self.gloss_trans.pack(side="left", padx=5)

        ctk.CTkButton(gf, text="Add", width=60, command=self._add_glossary).pack(side="left", padx=5)

        self.gloss_list = ctk.CTkTextbox(scroll, height=100, font=ctk.CTkFont(size=11), state="disabled")
        self.gloss_list.pack(fill="x", padx=10, pady=5)
        self._refresh_glossary_list()

        # ── UI Settings ──
        ctk.CTkLabel(scroll, text="Appearance", font=ctk.CTkFont(size=15, weight="bold")).pack(anchor="w", padx=10, pady=(20, 3))

        uf = ctk.CTkFrame(scroll, fg_color="transparent")
        uf.pack(fill="x", padx=10, pady=5)

        ctk.CTkLabel(uf, text="Theme:").pack(side="left")
        self.theme_menu = ctk.CTkComboBox(uf, values=["dark", "light", "system"], width=120,
                                          command=self._on_theme_change)
        self.theme_menu.set(Settings.get("theme"))
        self.theme_menu.pack(side="left", padx=5)

        ctk.CTkLabel(uf, text="Font Size:").pack(side="left", padx=(20, 0))
        self.font_size_menu = ctk.CTkComboBox(uf, values=["12", "14", "16", "18", "20"], width=80)
        self.font_size_menu.set(str(Settings.get("font_size")))
        self.font_size_menu.pack(side="left", padx=5)

        # ── Save Button ──
        ctk.CTkButton(
            scroll, text="Save All Settings",
            font=ctk.CTkFont(size=15, weight="bold"),
            height=45, width=200,
            fg_color="#27ae60", hover_color="#2ecc71",
            command=self._save_settings,
        ).pack(pady=20)

        self.save_status = ctk.CTkLabel(scroll, text="", font=ctk.CTkFont(size=12))
        self.save_status.pack()

    # ═══════════════════════════════════════
    #  ENGINE HANDLERS
    # ═══════════════════════════════════════

    def _on_engine_change(self, name):
        idx = self.engine_display.index(name)
        Translator.set_engine(self.engine_keys[idx])

    def _on_gender_change(self):
        TTS.set_gender(self.male_voice.get())

    def _on_theme_change(self, theme):
        ctk.set_appearance_mode(theme)
        Settings.set("theme", theme)

    # ═══════════════════════════════════════
    #  LANGUAGE HANDLERS
    # ═══════════════════════════════════════

    def _on_source_lang_change(self, name):
        idx = self.lang_names.index(name)
        self.source_lang = self.lang_codes[idx]

    def _on_target_lang_change(self, name):
        idx = self.target_lang_names.index(name)
        self.target_lang = self.target_lang_codes[idx]

    def _swap_languages(self):
        if self.source_lang == "auto":
            return
        self.source_lang, self.target_lang = self.target_lang, self.source_lang
        self.src_lang_menu.set(config.LANGUAGES.get(self.source_lang, ("Auto Detect",))[0])
        self.tgt_lang_menu.set(config.LANGUAGES[self.target_lang][0])

        src = self.source_text.get("1.0", "end-1c")
        tgt = self.target_text.get("1.0", "end-1c")
        self.source_text.delete("1.0", "end")
        self.source_text.insert("1.0", tgt)
        self._set_target_text(src)

    # ═══════════════════════════════════════
    #  MODEL LOADING
    # ═══════════════════════════════════════

    def _load_model_async(self):
        def _load():
            self.transcriber.load_model(on_progress=self._status)
            self.after(0, self._on_model_loaded)
        threading.Thread(target=_load, daemon=True).start()

    def _on_model_loaded(self):
        self._status("Ready")
        self.status_label.configure(text_color="#2ecc71")
        self.record_btn.configure(state="normal")
        self.conv_record_btn.configure(state="normal")

    def _status(self, msg):
        self.after(0, lambda: self.status_label.configure(text=msg))

    # ═══════════════════════════════════════
    #  RECORDING (Translate tab)
    # ═══════════════════════════════════════

    def _toggle_recording(self):
        if not self.is_recording:
            self.is_recording = True
            self.record_btn.configure(text="Stop Recording", fg_color="#27ae60", hover_color="#2ecc71")
            self.rec_indicator.configure(text="Listening...")
            self.recorder.start()
        else:
            self.is_recording = False
            self.record_btn.configure(text="Start Recording", fg_color="#c0392b", hover_color="#e74c3c")
            self.rec_indicator.configure(text="")
            self.recorder.stop()

    def _on_recorder_status(self, status):
        def _update():
            if status == "speaking":
                self.rec_indicator.configure(text="Speaking detected...", text_color="#f39c12")
            elif status == "recording":
                self.rec_indicator.configure(text="Listening...", text_color="#e74c3c")
            elif status == "stopped":
                self.rec_indicator.configure(text="")
        self.after(0, _update)

    def _on_speech_segment(self, audio_data: np.ndarray):
        def _process():
            self._status("Transcribing...")
            lang = None if self.source_lang == "auto" else self.source_lang
            text, detected = self.transcriber.transcribe(audio_data, language=lang)

            if text and text.strip():
                if self.source_lang == "auto" and detected:
                    det_name = config.LANGUAGES.get(detected, (detected,))[0]
                    self.after(0, lambda: self.src_detected_label.configure(text=f"Detected: {det_name}"))

                self.after(0, lambda: self._handle_transcription(text, detected))
            self._status("Ready")

        threading.Thread(target=_process, daemon=True).start()

    def _handle_transcription(self, text, detected_lang=None):
        current = self.source_text.get("1.0", "end-1c").strip()
        if current:
            self.source_text.insert("end", "\n" + text)
        else:
            self.source_text.delete("1.0", "end")
            self.source_text.insert("1.0", text)
        self._do_translate(text)

    # ═══════════════════════════════════════
    #  TRANSLATION
    # ═══════════════════════════════════════

    def _translate_text_input(self):
        text = self.source_text.get("1.0", "end-1c").strip()
        if not text:
            return
        self._do_translate(text)

    def _do_translate(self, text):
        src = self.source_lang
        tgt = self.target_lang
        engine_name = Translator.get_engine_name()

        def _run():
            self._status(f"Translating ({engine_name})...")
            result = Translator.translate(text, src, tgt)

            def _show():
                self._set_target_text(result)
                self.engine_badge.configure(text=f"via {engine_name}")
                self._status("Ready")

                # Save to history
                if not result.startswith("[Translation Error"):
                    History.add(text, result, src, tgt, engine_name)

                if self.auto_speak.get() and result and not result.startswith("[Translation Error"):
                    self._speak_text("target")

            self.after(0, _show)

        threading.Thread(target=_run, daemon=True).start()

    # ═══════════════════════════════════════
    #  CONVERSATION MODE
    # ═══════════════════════════════════════

    def _toggle_conversation(self):
        if not self.is_conv_recording:
            self.is_conv_recording = True
            self.conv_record_btn.configure(text="Stop", fg_color="#e74c3c", hover_color="#c0392b")
            self.conv_status.configure(text="Listening...", text_color="#2ecc71")

            # Use fast_mode recorder for low latency
            self.conv_recorder = AudioRecorder(
                on_speech_segment=self._on_conv_speech,
                on_status=self._on_conv_recorder_status,
                fast_mode=True,
            )
            self.conv_recorder.start()
        else:
            self.is_conv_recording = False
            self.conv_record_btn.configure(text="Start Conversation", fg_color="#2980b9", hover_color="#3498db")
            self.conv_status.configure(text="")
            self.conv_p1_header.configure(text="Waiting...")
            self.conv_p2_header.configure(text="Waiting...")
            if self.conv_recorder:
                self.conv_recorder.stop()

    def _on_conv_recorder_status(self, status):
        def _update():
            if status == "speaking":
                self.conv_status.configure(text="Speaking...", text_color="#f39c12")
            elif status == "recording":
                self.conv_status.configure(text="Listening...", text_color="#2ecc71")
            elif status == "stopped":
                self.conv_status.configure(text="")
        self.after(0, _update)

    def _on_conv_speech(self, audio_data: np.ndarray):
        import time as _time

        def _process():
            t0 = _time.time()

            # Get language codes from UI
            lang1_name = self.conv_lang1_menu.get()
            lang2_name = self.conv_lang2_menu.get()
            idx1 = self.target_lang_names.index(lang1_name)
            idx2 = self.target_lang_names.index(lang2_name)
            lang1 = self.target_lang_codes[idx1]
            lang2 = self.target_lang_codes[idx2]

            # Transcribe with auto language detection
            text, detected = self.transcriber.transcribe(audio_data, language=None)
            t1 = _time.time()

            if not text or not text.strip():
                return

            # Determine speaker based on detected language
            det_base = detected.split("-")[0] if detected else ""
            lang1_base = lang1.split("-")[0]
            lang2_base = lang2.split("-")[0]

            if det_base == lang1_base:
                src, tgt = lang1, lang2
                is_person1 = True
            else:
                src, tgt = lang2, lang1
                is_person1 = False

            # Translate (use Google for speed in conversation)
            translated = Translator.translate(text, src, tgt)
            t2 = _time.time()

            if not translated or translated.startswith("[Translation Error"):
                return

            latency = t2 - t0

            def _show():
                # Update the correct pane
                if is_person1:
                    # Person 1 spoke -> show original on P1, translation on P2
                    self.conv_p1_header.configure(text=f"Said ({latency:.1f}s):")
                    self._set_conv_pane(self.conv_p1_text, text)
                    self.conv_p2_header.configure(text=f"Translation:")
                    self._set_conv_pane(self.conv_p2_text, translated)
                else:
                    # Person 2 spoke -> show original on P2, translation on P1
                    self.conv_p2_header.configure(text=f"Said ({latency:.1f}s):")
                    self._set_conv_pane(self.conv_p2_text, text)
                    self.conv_p1_header.configure(text=f"Translation:")
                    self._set_conv_pane(self.conv_p1_text, translated)

                self.conv_status.configure(text=f"Latency: {latency:.1f}s", text_color="#2ecc71")

                # Speak the translation
                TTS.speak(translated, tgt)

            self.after(0, _show)

        threading.Thread(target=_process, daemon=True).start()

    def _set_conv_pane(self, textbox, text):
        """Set text in a conversation pane, keeping last few entries."""
        textbox.configure(state="normal")
        current = textbox.get("1.0", "end-1c").strip()
        if current:
            # Keep last 5 entries
            lines = current.split("\n---\n")
            if len(lines) > 5:
                lines = lines[-5:]
            textbox.delete("1.0", "end")
            textbox.insert("1.0", "\n---\n".join(lines) + "\n---\n" + text)
        else:
            textbox.insert("1.0", text)
        textbox.see("end")
        textbox.configure(state="disabled")

    def _clear_conv_log(self):
        for tb in [self.conv_p1_text, self.conv_p2_text]:
            tb.configure(state="normal")
            tb.delete("1.0", "end")
            tb.configure(state="disabled")
        self.conv_p1_header.configure(text="Waiting...")
        self.conv_p2_header.configure(text="Waiting...")
        self.conv_log.configure(state="disabled")

    def _export_conv_log(self):
        p1 = self.conv_p1_text.get("1.0", "end-1c")
        p2 = self.conv_p2_text.get("1.0", "end-1c")
        text = f"=== Person 1 ===\n{p1}\n\n=== Person 2 ===\n{p2}"
        if not p1.strip() and not p2.strip():
            return
        path = filedialog.asksaveasfilename(defaultextension=".txt", filetypes=[("Text", "*.txt")])
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(text)
            self._status("Conversation exported!")

    # ═══════════════════════════════════════
    #  CLIPBOARD
    # ═══════════════════════════════════════

    def _toggle_clipboard(self):
        if self.clipboard_monitor.is_running:
            self.clipboard_monitor.stop()
            self.clip_btn.configure(text="Clipboard: OFF", fg_color="gray30")
        else:
            self.clipboard_monitor.start()
            self.clip_btn.configure(text="Clipboard: ON", fg_color="#2980b9")

    def _on_clipboard_text(self, text):
        if not text.strip():
            return
        self.source_text.delete("1.0", "end")
        self.source_text.insert("1.0", text)
        self.tabs.set("Translate")
        self._do_translate(text)

    def _on_global_hotkey(self):
        """Global Ctrl+Shift+T: translate clipboard content."""
        try:
            text = self.clipboard_get()
            if text and text.strip():
                self.after(0, lambda: self._on_clipboard_text(text))
        except Exception:
            pass

    # ═══════════════════════════════════════
    #  HISTORY
    # ═══════════════════════════════════════

    def _load_history(self):
        entries = History.get_recent(50)
        stats = History.get_stats()
        self.history_stats.configure(
            text=f"Total: {stats['total_translations']} translations | {stats['total_characters']:,} chars"
        )
        self._display_history(entries)

    def _search_history(self):
        query = self.history_search.get().strip()
        entries = History.search(query, limit=50)
        self._display_history(entries)

    def _display_history(self, entries):
        self.history_list.configure(state="normal")
        self.history_list.delete("1.0", "end")

        if not entries:
            self.history_list.insert("1.0", "No translations found.")
        else:
            for e in entries:
                src_name = config.LANGUAGES.get(e["source_lang"], (e["source_lang"],))[0]
                tgt_name = config.LANGUAGES.get(e["target_lang"], (e["target_lang"],))[0]
                self.history_list.insert("end",
                    f"[{e['timestamp']}] {e['engine']} | {src_name} -> {tgt_name}\n"
                    f"  {e['source_text']}\n"
                    f"  >> {e['translated_text']}\n"
                    f"{'─' * 60}\n"
                )

        self.history_list.configure(state="disabled")

    def _export_history(self, fmt):
        ext = ".txt" if fmt == "txt" else ".csv"
        path = filedialog.asksaveasfilename(defaultextension=ext,
                                            filetypes=[("Text" if fmt == "txt" else "CSV", f"*{ext}")])
        if path:
            if fmt == "txt":
                History.export_txt(path)
            else:
                History.export_csv(path)
            self._status(f"History exported to {path}")

    def _clear_history_db(self):
        History.clear_all()
        self._load_history()
        self._status("History cleared")

    # ═══════════════════════════════════════
    #  SETTINGS HANDLERS
    # ═══════════════════════════════════════

    def _test_local(self):
        self.local_test_label.configure(text="Testing...", text_color="gray")

        def _run():
            try:
                import requests
                url = self.set_local_url.get().strip()
                if "11434" in url:
                    test_url = url.split("/api")[0] + "/api/tags"
                    resp = requests.get(test_url, timeout=10)
                    resp.raise_for_status()
                    models = [m["name"] for m in resp.json().get("models", [])]
                    msg = f"OK! Models: {', '.join(models[:5])}"
                else:
                    resp = requests.get(url, timeout=10)
                    msg = f"OK! Status: {resp.status_code}"
                self.after(0, lambda: self.local_test_label.configure(text=msg, text_color="#2ecc71"))
            except Exception as e:
                self.after(0, lambda: self.local_test_label.configure(text=str(e)[:80], text_color="#e74c3c"))

        threading.Thread(target=_run, daemon=True).start()

    def _test_api(self):
        self.api_test_label.configure(text="Testing...", text_color="gray")

        def _run():
            try:
                import requests
                base = self.set_api_url.get().strip().rstrip("/")
                key = self.set_api_key.get().strip()
                headers = {"Authorization": f"Bearer {key}"}
                resp = requests.get(f"{base}/models", headers=headers, timeout=15)
                resp.raise_for_status()
                self.after(0, lambda: self.api_test_label.configure(text="Connected!", text_color="#2ecc71"))
            except Exception as e:
                self.after(0, lambda: self.api_test_label.configure(text=str(e)[:80], text_color="#e74c3c"))

        threading.Thread(target=_run, daemon=True).start()

    def _save_settings(self):
        Settings.set_many({
            "local_ai_url": self.set_local_url.get().strip(),
            "local_ai_model": self.set_local_model.get().strip(),
            "local_ai_type": self.set_local_type.get(),
            "api_ai_base_url": self.set_api_url.get().strip(),
            "api_ai_key": self.set_api_key.get().strip(),
            "api_ai_model": self.set_api_model.get().strip(),
            "whisper_model": self.set_whisper.get(),
            "font_size": int(self.font_size_menu.get()),
            "theme": self.theme_menu.get(),
        })
        self.save_status.configure(text="Settings saved!", text_color="#2ecc71")
        self.after(3000, lambda: self.save_status.configure(text=""))

    def _add_glossary(self):
        term = self.gloss_term.get().strip()
        trans = self.gloss_trans.get().strip()
        if term and trans:
            Settings.set_glossary_entry(term, trans)
            self.gloss_term.delete(0, "end")
            self.gloss_trans.delete(0, "end")
            self._refresh_glossary_list()

    def _refresh_glossary_list(self):
        glossary = Settings.get_glossary()
        self.gloss_list.configure(state="normal")
        self.gloss_list.delete("1.0", "end")
        if glossary:
            for term, trans in glossary.items():
                self.gloss_list.insert("end", f"  {term}  =>  {trans}\n")
        else:
            self.gloss_list.insert("1.0", "  No glossary entries yet.")
        self.gloss_list.configure(state="disabled")

    # ═══════════════════════════════════════
    #  TTS
    # ═══════════════════════════════════════

    def _speak_text(self, which):
        if self.is_speaking:
            return
        if which == "source":
            text = self.source_text.get("1.0", "end-1c").strip()
            lang = self.source_lang if self.source_lang != "auto" else detect_language(text)
        else:
            text = self.target_text.get("1.0", "end-1c").strip()
            lang = self.target_lang

        if not text:
            return

        self.is_speaking = True
        self._status("Speaking...")

        def _done():
            self.is_speaking = False
            self._status("Ready")

        TTS.speak(text, lang, on_done=_done)

    # ═══════════════════════════════════════
    #  HELPERS
    # ═══════════════════════════════════════

    def _set_target_text(self, text):
        self.target_text.configure(state="normal")
        self.target_text.delete("1.0", "end")
        self.target_text.insert("1.0", text)
        self.target_text.configure(state="disabled")

    def _clear_source(self):
        self.source_text.delete("1.0", "end")
        self.src_detected_label.configure(text="")
