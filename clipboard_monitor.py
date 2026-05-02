"""
Clipboard monitor: watches clipboard for new text and auto-translates.
Global hotkey support for translate-on-demand from any app.
"""

import threading
import time


class ClipboardMonitor:
    """Monitors clipboard changes and triggers translation callback."""

    def __init__(self, root, on_new_text=None):
        """
        Args:
            root: tkinter root window (for clipboard access)
            on_new_text: callback(text: str) called when clipboard changes
        """
        self.root = root
        self.on_new_text = on_new_text
        self._running = False
        self._thread = None
        self._last_text = ""

    def start(self):
        if self._running:
            return
        self._running = True
        # Initialize with current clipboard
        try:
            self._last_text = self.root.clipboard_get()
        except Exception:
            self._last_text = ""
        self._thread = threading.Thread(target=self._watch_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False

    @property
    def is_running(self):
        return self._running

    def _watch_loop(self):
        while self._running:
            try:
                current = self.root.clipboard_get()
                if current and current != self._last_text and current.strip():
                    self._last_text = current
                    if self.on_new_text:
                        self.root.after(0, lambda t=current: self.on_new_text(t))
            except Exception:
                pass
            time.sleep(0.5)


class GlobalHotkey:
    """Global hotkey listener using pynput."""

    def __init__(self, on_hotkey=None):
        self.on_hotkey = on_hotkey
        self._listener = None

    def start(self):
        try:
            from pynput import keyboard

            def on_activate():
                if self.on_hotkey:
                    self.on_hotkey()

            # Ctrl+Shift+T
            hotkey = keyboard.HotKey(
                keyboard.HotKey.parse("<ctrl>+<shift>+t"),
                on_activate,
            )

            def for_canonical(f):
                return lambda k: f(self._listener.canonical(k))

            self._listener = keyboard.Listener(
                on_press=for_canonical(hotkey.press),
                on_release=for_canonical(hotkey.release),
            )
            self._listener.daemon = True
            self._listener.start()
            return True
        except ImportError:
            print("pynput not installed - global hotkey disabled")
            return False
        except Exception as e:
            print(f"Hotkey error: {e}")
            return False

    def stop(self):
        if self._listener:
            self._listener.stop()
            self._listener = None
