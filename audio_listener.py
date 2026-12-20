"""System audio capture (Windows WASAPI Loopback) with Silero VAD segmentation.

Captures system output audio via PyAudioWPatch, resamples to 16 kHz mono float32,
filters silence using Silero VAD, and pushes clean speech utterances into a Queue.
"""

from __future__ import annotations

import logging
import queue
import threading
from collections import deque
from typing import Callable, Optional

import numpy as np
import pyaudiowpatch as pyaudio
import torch
import torchaudio

logger = logging.getLogger(__name__)

TARGET_SAMPLE_RATE = 16000
VAD_WINDOW_SAMPLES = 512  # Silero VAD v5 requires 512 samples at 16 kHz (32 ms)


class AudioDeviceError(RuntimeError):
    """Raised when no usable Windows WASAPI loopback device can be opened."""


class VADLoadError(RuntimeError):
    """Raised when Silero VAD fails to load."""


class AudioListener:
    """Listens to Windows default WASAPI loopback audio and segments speech with Silero VAD."""

    def __init__(
        self,
        audio_queue: queue.Queue[Optional[np.ndarray]],
        vad_threshold: float = 0.5,
        silence_duration: float = 0.45,
        min_speech_duration: float = 0.25,
        soft_max_speech_duration: float = 3.0,
        max_speech_duration: float = 5.0,
        pre_speech_pad_ms: int = 160,
        on_status: Optional[Callable[[str], None]] = None,
        on_error: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.audio_queue = audio_queue
        self.vad_threshold = vad_threshold
        self.silence_duration = silence_duration
        self.min_speech_duration = min_speech_duration
        self.soft_max_speech_duration = soft_max_speech_duration
        self.max_speech_duration = max_speech_duration
        self.pre_speech_pad_frames = max(
            1, int((pre_speech_pad_ms / 1000.0) * TARGET_SAMPLE_RATE / VAD_WINDOW_SAMPLES)
        )
        self._on_status = on_status
        self._on_error = on_error

        self._stop_event = threading.Event()
        self._pause_event = threading.Event()  # Set when paused
        self._thread: Optional[threading.Thread] = None
        self._vad_model: Optional[torch.nn.Module] = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def is_paused(self) -> bool:
        return self._pause_event.is_set()

    def set_paused(self, paused: bool) -> None:
        if paused:
            self._pause_event.set()
        else:
            self._pause_event.clear()

    def start(self) -> None:
        if self.is_running:
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop, name="AudioListenerThread", daemon=True
        )
        self._thread.start()

    def stop(self, timeout: float = 3.0) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        self._thread = None

    def _emit_status(self, msg: str) -> None:
        logger.info(msg)
        if self._on_status:
            self._on_status(msg)

    def _emit_error(self, msg: str) -> None:
        logger.error(msg)
        if self._on_error:
            self._on_error(msg)

    def _load_vad_model(self):
        if self._vad_model is not None:
            return self._vad_model

        self._emit_status("Đang tải Silero VAD...")
        try:
            torch.set_num_threads(1)
            use_onnx = not hasattr(torch.jit, "load")
            try:
                model, _ = torch.hub.load(
                    repo_or_dir="snakers4/silero-vad",
                    model="silero_vad",
                    onnx=use_onnx,
                    force_reload=False,
                    trust_repo=True,
                    verbose=False,
                )
            except AttributeError:
                if use_onnx:
                    raise
                model, _ = torch.hub.load(
                    repo_or_dir="snakers4/silero-vad",
                    model="silero_vad",
                    onnx=True,
                    force_reload=False,
                    trust_repo=True,
                    verbose=False,
                )

            if hasattr(model, "eval"):
                model.eval()
            self._vad_model = model
            return model
        except Exception as exc:
            raise VADLoadError(
                f"Không thể tải Silero VAD (kiểm tra kết nối mạng ở lần chạy đầu tiên): {exc}"
            ) from exc

    @staticmethod
    def _find_loopback_device(p: pyaudio.PyAudio) -> dict:
        """Return default WASAPI loopback device info dict, or raise AudioDeviceError."""
        try:
            return p.get_default_wasapi_loopback()
        except (OSError, LookupError) as primary_err:
            logger.warning(
                "Không lấy được default WASAPI loopback (%s); thử quét danh sách thiết bị...",
                primary_err,
            )
            try:
                for device in p.get_loopback_device_info_generator():
                    if device.get("maxInputChannels", 0) > 0:
                        return device
            except Exception as scan_err:
                raise AudioDeviceError(
                    f"Không tìm thấy thiết bị WASAPI Loopback trên Windows: {scan_err}"
                ) from scan_err
            raise AudioDeviceError(
                "Không tìm thấy thiết bị âm thanh Loopback (WASAPI). "
                "Hãy đảm bảo loa/tai nghe mặc định đang được kết nối."
            ) from primary_err

    @staticmethod
    def _open_stream(
        p: pyaudio.PyAudio,
        device_info: dict,
        stream_callback=None,
    ) -> tuple[pyaudio.Stream, int, int, int]:
        """Open WASAPI loopback stream; prefers float32, falls back to int16."""
        device_index = int(device_info["index"])
        native_rate = int(round(device_info["defaultSampleRate"]))
        channels = max(1, int(device_info["maxInputChannels"]))
        # Read ~32ms per chunk at native sample rate
        frames_per_buffer = max(512, int(native_rate * 0.032))

        for audio_format in (pyaudio.paFloat32, pyaudio.paInt16):
            try:
                stream = p.open(
                    format=audio_format,
                    channels=channels,
                    rate=native_rate,
                    input=True,
                    input_device_index=device_index,
                    frames_per_buffer=frames_per_buffer,
                    stream_callback=stream_callback,
                )
                return stream, native_rate, channels, audio_format
            except OSError as exc:
                logger.warning(
                    "Không mở được stream với format %s (rate=%d, ch=%d): %s",
                    audio_format,
                    native_rate,
                    channels,
                    exc,
                )

        raise AudioDeviceError(
            f"Không thể mở luồng thu âm từ thiết bị '{device_info.get('name', 'Unknown')}'."
        )

    @staticmethod
    def _to_mono_float32(raw_bytes: bytes, channels: int, audio_format: int) -> np.ndarray:
        if audio_format == pyaudio.paFloat32:
            data = np.frombuffer(raw_bytes, dtype=np.float32)
        else:
            data = np.frombuffer(raw_bytes, dtype=np.int16).astype(np.float32) / 32768.0

        if channels > 1:
            usable = (data.size // channels) * channels
            data = data[:usable].reshape(-1, channels).mean(axis=1)
        return np.ascontiguousarray(data, dtype=np.float32)

    @staticmethod
    def _resample_to_16k(
        mono_audio: np.ndarray,
        native_rate: int,
        resampler: Optional[torchaudio.transforms.Resample],
    ) -> np.ndarray:
        if native_rate == TARGET_SAMPLE_RATE or mono_audio.size == 0:
            return mono_audio

        if resampler is not None:
            tensor = torch.from_numpy(mono_audio)
            resampled = resampler(tensor)
            return resampled.numpy().astype(np.float32, copy=False)

        # Fallback linear interpolation if torchaudio resampler unavailable
        target_len = int(round(mono_audio.size * TARGET_SAMPLE_RATE / native_rate))
        if target_len <= 0:
            return np.empty(0, dtype=np.float32)
        x_old = np.linspace(0.0, 1.0, num=mono_audio.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
        return np.interp(x_new, x_old, mono_audio).astype(np.float32)

    def _enqueue_utterance(self, frames: list[np.ndarray]) -> None:
        if not frames:
            return
        utterance = np.concatenate(frames).astype(np.float32, copy=False)
        duration = utterance.size / TARGET_SAMPLE_RATE
        if duration < self.min_speech_duration:
            return

        # Keep queue bounded so live subtitles never accumulate stale lag
        if self.audio_queue.full():
            try:
                self.audio_queue.get_nowait()
            except queue.Empty:
                pass
        try:
            self.audio_queue.put_nowait(utterance)
        except queue.Full:
            pass

    def _run_loop(self) -> None:
        p: Optional[pyaudio.PyAudio] = None
        stream: Optional[pyaudio.Stream] = None

        try:
            vad_model = self._load_vad_model()
        except VADLoadError as exc:
            self._emit_error(str(exc))
            return

        try:
            raw_queue: queue.Queue[bytes] = queue.Queue(maxsize=64)

            def _audio_callback(in_data, frame_count, time_info, status_flags):
                if in_data and not self._stop_event.is_set():
                    if raw_queue.full():
                        try:
                            raw_queue.get_nowait()
                        except queue.Empty:
                            pass
                    try:
                        raw_queue.put_nowait(in_data)
                    except queue.Full:
                        pass
                return (None, pyaudio.paContinue)

            p = pyaudio.PyAudio()
            device_info = self._find_loopback_device(p)
            device_name = device_info.get("name", "WASAPI Loopback")
            stream, native_rate, channels, audio_format = self._open_stream(
                p, device_info, stream_callback=_audio_callback
            )
            stream.start_stream()
            self._emit_status(f"Đang lắng nghe: {device_name}")

            resampler: Optional[torchaudio.transforms.Resample] = None
            if native_rate != TARGET_SAMPLE_RATE:
                try:
                    resampler = torchaudio.transforms.Resample(
                        orig_freq=native_rate, new_freq=TARGET_SAMPLE_RATE
                    )
                except Exception as exc:
                    logger.warning("torchaudio Resample thất bại (%s), dùng numpy fallback.", exc)

            frame_duration = VAD_WINDOW_SAMPLES / TARGET_SAMPLE_RATE
            silence_frames_limit = max(1, int(round(self.silence_duration / frame_duration)))
            soft_silence_frames_limit = max(2, int(round(0.16 / frame_duration)))
            soft_max_speech_frames = max(
                1, int(round(self.soft_max_speech_duration / frame_duration))
            )
            max_speech_frames = max(1, int(round(self.max_speech_duration / frame_duration)))

            pending_samples = np.empty(0, dtype=np.float32)
            pre_buffer: deque[np.ndarray] = deque(maxlen=self.pre_speech_pad_frames)
            speech_frames: list[np.ndarray] = []
            in_speech = False
            silence_frames = 0
            was_paused = False

            vad_model.reset_states()

            while not self._stop_event.is_set():
                try:
                    raw_data = raw_queue.get(timeout=0.15)
                except queue.Empty:
                    # On Windows WASAPI loopback, silence stops firing callbacks.
                    # Flush any pending utterance once audio stops flowing.
                    if in_speech and speech_frames and not self._pause_event.is_set():
                        self._enqueue_utterance(speech_frames)
                        speech_frames.clear()
                        in_speech = False
                        silence_frames = 0
                        vad_model.reset_states()
                    continue

                if self._pause_event.is_set():
                    if not was_paused:
                        pending_samples = np.empty(0, dtype=np.float32)
                        pre_buffer.clear()
                        speech_frames.clear()
                        in_speech = False
                        silence_frames = 0
                        vad_model.reset_states()
                        was_paused = True
                    continue
                elif was_paused:
                    was_paused = False

                mono = self._to_mono_float32(raw_data, channels, audio_format)
                resampled = self._resample_to_16k(mono, native_rate, resampler)
                if resampled.size == 0:
                    continue

                pending_samples = (
                    np.concatenate((pending_samples, resampled))
                    if pending_samples.size > 0
                    else resampled
                )

                offset = 0
                total_len = pending_samples.size
                while offset + VAD_WINDOW_SAMPLES <= total_len:
                    frame = pending_samples[offset : offset + VAD_WINDOW_SAMPLES]
                    offset += VAD_WINDOW_SAMPLES

                    with torch.no_grad():
                        speech_prob = float(
                            vad_model(torch.from_numpy(frame), TARGET_SAMPLE_RATE).item()
                        )

                    if speech_prob >= self.vad_threshold:
                        if not in_speech:
                            in_speech = True
                            speech_frames.extend(pre_buffer)
                            pre_buffer.clear()
                        speech_frames.append(frame)
                        silence_frames = 0

                        if len(speech_frames) >= max_speech_frames:
                            self._enqueue_utterance(speech_frames)
                            speech_frames.clear()
                            in_speech = False
                            silence_frames = 0
                            vad_model.reset_states()
                    else:
                        if in_speech:
                            speech_frames.append(frame)
                            silence_frames += 1
                            reached_soft_cut = (
                                len(speech_frames) >= soft_max_speech_frames
                                and silence_frames >= soft_silence_frames_limit
                            )
                            if silence_frames >= silence_frames_limit or reached_soft_cut:
                                self._enqueue_utterance(speech_frames)
                                speech_frames.clear()
                                in_speech = False
                                silence_frames = 0
                                vad_model.reset_states()
                        else:
                            pre_buffer.append(frame)

                if offset > 0:
                    pending_samples = pending_samples[offset:]

            # Flush any trailing speech when stopping cleanly
            if in_speech and speech_frames and not self._pause_event.is_set():
                self._enqueue_utterance(speech_frames)

        except AudioDeviceError as exc:
            self._emit_error(str(exc))
        except Exception as exc:
            self._emit_error(f"Lỗi không xác định trong bộ thu âm: {exc}")
        finally:
            if stream is not None:
                try:
                    stream.stop_stream()
                    stream.close()
                except Exception:
                    pass
            if p is not None:
                try:
                    p.terminate()
                except Exception:
                    pass
