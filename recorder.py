"""
Audio recorder with Voice Activity Detection (VAD).
Records from microphone and detects speech segments in real-time.

Two modes:
- Normal: standard settings for translate tab
- Fast: aggressive settings for real-time conversation (lower latency)
"""

import collections
import threading
import numpy as np
import sounddevice as sd
import webrtcvad

import config


class AudioRecorder:
    """Records audio from microphone with VAD-based speech detection."""

    def __init__(self, on_speech_segment=None, on_status=None, fast_mode=False):
        """
        Args:
            on_speech_segment: callback(audio_data: np.ndarray)
            on_status: callback(status: str)
            fast_mode: if True, use aggressive settings for low-latency conversation
        """
        self.on_speech_segment = on_speech_segment
        self.on_status = on_status
        self.fast_mode = fast_mode

        self.sample_rate = config.SAMPLE_RATE
        self.channels = config.CHANNELS
        self.block_duration = config.BLOCK_DURATION_MS
        self.block_size = int(self.sample_rate * self.block_duration / 1000)

        # Fast mode: more aggressive VAD, shorter silence = quicker response
        if fast_mode:
            self.vad = webrtcvad.Vad(3)  # most aggressive
            self.silence_threshold = 12   # ~360ms silence = end of speech
            self.min_speech_frames = 6    # ~180ms minimum speech
            self.trigger_ratio = 0.5      # easier to trigger
        else:
            self.vad = webrtcvad.Vad(config.VAD_AGGRESSIVENESS)
            self.silence_threshold = config.SILENCE_THRESHOLD
            self.min_speech_frames = config.MIN_SPEECH_FRAMES
            self.trigger_ratio = 0.6

        self.is_recording = False
        self._stream = None
        self._thread = None
        self._lock = threading.Lock()

        self._ring_buffer = collections.deque(maxlen=self.silence_threshold)
        self._speech_frames = []
        self._triggered = False
        self._silent_count = 0

    def start(self):
        if self.is_recording:
            return

        self.is_recording = True
        self._speech_frames = []
        self._triggered = False
        self._silent_count = 0
        self._ring_buffer.clear()

        self._thread = threading.Thread(target=self._record_loop, daemon=True)
        self._thread.start()

        if self.on_status:
            self.on_status("recording")

    def stop(self):
        self.is_recording = False
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None

        with self._lock:
            if self._speech_frames and len(self._speech_frames) >= self.min_speech_frames:
                self._emit_speech()

        if self.on_status:
            self.on_status("stopped")

    def _record_loop(self):
        try:
            self._stream = sd.InputStream(
                samplerate=self.sample_rate,
                channels=self.channels,
                dtype="int16",
                blocksize=self.block_size,
            )
            self._stream.start()

            while self.is_recording:
                data, overflowed = self._stream.read(self.block_size)
                if overflowed:
                    continue

                frame = data[:, 0] if data.ndim > 1 else data
                frame_bytes = frame.tobytes()

                try:
                    is_speech = self.vad.is_speech(frame_bytes, self.sample_rate)
                except Exception:
                    is_speech = False

                with self._lock:
                    if not self._triggered:
                        self._ring_buffer.append((frame.copy(), is_speech))
                        num_voiced = sum(1 for _, speech in self._ring_buffer if speech)

                        if num_voiced > self.trigger_ratio * self._ring_buffer.maxlen:
                            self._triggered = True
                            self._speech_frames = [f for f, _ in self._ring_buffer]
                            self._ring_buffer.clear()
                            self._silent_count = 0
                            if self.on_status:
                                self.on_status("speaking")
                    else:
                        self._speech_frames.append(frame.copy())

                        if not is_speech:
                            self._silent_count += 1
                        else:
                            self._silent_count = 0

                        if self._silent_count >= self.silence_threshold:
                            self._triggered = False
                            if len(self._speech_frames) >= self.min_speech_frames:
                                self._emit_speech()
                            self._speech_frames = []
                            self._silent_count = 0
                            self._ring_buffer.clear()
                            if self.on_status:
                                self.on_status("recording")

        except Exception as e:
            print(f"Recording error: {e}")
            if self.on_status:
                self.on_status(f"error: {e}")
        finally:
            self.is_recording = False

    def _emit_speech(self):
        if self.on_speech_segment and self._speech_frames:
            audio = np.concatenate(self._speech_frames)
            self.on_speech_segment(audio)
