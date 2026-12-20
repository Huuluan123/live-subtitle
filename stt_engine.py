"""Local Speech-to-Text engine powered by Faster-Whisper.

Automatically selects CUDA (float16) when available or CPU (int8) otherwise,
and performs automatic language detection on 16 kHz mono float32 audio chunks.
"""

from __future__ import annotations

import ctypes
import logging
import os
import re
from dataclasses import dataclass
from typing import Optional

import ctranslate2
import numpy as np
from faster_whisper import WhisperModel

logger = logging.getLogger(__name__)


def _register_nvidia_dll_dirs() -> None:
    """Expose pip-installed NVIDIA CUDA DLL folders (Windows) before loading cublas/cudnn."""
    if os.name != "nt":
        return
    import sys
    from pathlib import Path

    for base in (Path(sys.prefix) / "Lib" / "site-packages" / "nvidia",):
        if not base.is_dir():
            continue
        for bin_dir in base.glob("*/bin"):
            if bin_dir.is_dir():
                try:
                    os.add_dll_directory(str(bin_dir))
                except OSError:
                    pass
                bin_str = str(bin_dir)
                if bin_str not in os.environ.get("PATH", ""):
                    os.environ["PATH"] = bin_str + os.pathsep + os.environ.get("PATH", "")


def _has_cuda_runtime() -> bool:
    """Return True only when CTranslate2 sees a CUDA GPU AND cublas64_12.dll can load."""
    if ctranslate2.get_cuda_device_count() <= 0:
        return False
    if os.name == "nt":
        _register_nvidia_dll_dirs()
        try:
            ctypes.WinDLL("cublas64_12.dll")
        except OSError:
            return False
    return True


@dataclass(frozen=True)
class TranscriptionSegment:
    """Single sentence-level utterance with audio start/end timestamps (seconds)."""

    text: str
    start: float
    end: float


@dataclass(frozen=True)
class TranscriptionResult:
    """Result of transcribing an audio segment."""

    text: str
    language: str
    language_probability: float
    segments: tuple[TranscriptionSegment, ...] = ()


_REPEATED_RUN_RE = re.compile(r"(.{1,3})\1{5,}")
_REPEATED_PHRASE_RE = re.compile(r"(.{4,30}?)(?:\s+\1){3,}", re.IGNORECASE)
_SENTENCE_END_CHARS = (".", "?", "!", "。", "？", "！")
_FILLER_ONLY_SET = {"ん", "う", "あ", "え", "お", "っ", "んー", "あー", "えー", "うー", "おー"}


def _clean_hallucinations(text: str) -> str:
    """Strip Whisper repetition-loop tails while preserving valid preceding speech.

    Returns an empty string when the segment is pure noise, filler, or a loop.
    """
    cleaned = text.strip()
    if not cleaned:
        return ""

    # Trim repeated phrase loops (e.g. "No wonder people. I'm sorry. I'm sorry. I'm sorry...")
    mp = _REPEATED_PHRASE_RE.search(cleaned)
    if mp:
        prefix = cleaned[: mp.start()].rstrip(" \t。、？！.,?!…ー〜～")
        if len(prefix) < 2:
            return ""
        cleaned = prefix

    # If a character repetition loop appears (e.g. 'ほとんど朝まで熟睡さ はぁぁぁぁぁ...'), trim only the loop tail
    m = _REPEATED_RUN_RE.search(cleaned)
    if m:
        prefix = cleaned[: m.start()].rstrip(" \t。、？！.,?!…ー〜～")
        # Also trim a short trailing grunt attached right before the loop (e.g. 'は' in 'はぁぁぁ...')
        prefix = re.sub(r"\s+[^\s]{1,2}$", "", prefix).strip()
        if len(prefix) < 2:
            return ""
        cleaned = prefix

    stripped_punct = re.sub(r"[\s。、？！.,?!…ー〜～]+", "", cleaned)
    if not stripped_punct or stripped_punct in _FILLER_ONLY_SET:
        return ""

    if len(stripped_punct) >= 12:
        most_common = max(stripped_punct.count(ch) for ch in set(stripped_punct))
        if most_common / len(stripped_punct) >= 0.75:
            return ""

    return cleaned


class STTEngineError(RuntimeError):
    """Raised when the Whisper model fails to load or transcribe."""


class STTEngine:
    """Faster-Whisper wrapper with auto device/compute_type selection and language detection."""

    def __init__(
        self,
        model_size: str = "small",
        device: str = "cpu",
        compute_type: Optional[str] = None,
        language: Optional[str] = None,
        task: str = "transcribe",
        cpu_threads: int = 0,
        beam_size: int = 1,
        no_speech_threshold: float = 0.65,
    ) -> None:
        self.model_size = model_size
        self.language = language.strip().lower() if language and language.strip().lower() != "auto" else None
        self.task = "translate" if task == "translate" else "transcribe"
        self.beam_size = beam_size
        self.no_speech_threshold = no_speech_threshold

        has_cuda = _has_cuda_runtime()
        if device == "auto":
            self.device = "cuda" if has_cuda else "cpu"
        elif device == "cuda" and not has_cuda:
            logger.warning(
                "CUDA thiếu thư viện runtime (cublas64_12.dll); tự động chuyển Whisper về CPU (int8). "
                "Để dùng GPU RTX 4050, chạy: pip install nvidia-cublas-cu12 nvidia-cudnn-cu12"
            )
            self.device = "cpu"
        else:
            self.device = device

        if cpu_threads <= 0 and self.device == "cpu":
            # Faster-Whisper defaults to only 4 threads when cpu_threads=0.
            # Using up to 8 threads speeds up CPU inference ~5x on multi-core PCs.
            self.cpu_threads = max(1, min(8, os.cpu_count() or 4))
        else:
            self.cpu_threads = cpu_threads

        if compute_type is None:
            self.compute_type = "float16" if self.device == "cuda" else "int8"
        else:
            self.compute_type = compute_type

        self._model: Optional[WhisperModel] = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load_model(self) -> None:
        """Load the Faster-Whisper model, falling back to CPU int8 if CUDA init fails."""
        if self._model is not None:
            return

        logger.info(
            "Đang tải Faster-Whisper model='%s', device='%s', compute_type='%s'",
            self.model_size,
            self.device,
            self.compute_type,
        )
        try:
            self._model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type,
                cpu_threads=self.cpu_threads,
            )
        except Exception as exc:
            if self.device == "cuda":
                logger.warning(
                    "Khởi tạo CUDA thất bại (%s). Tự động chuyển về CPU (int8).", exc
                )
                self.device = "cpu"
                self.compute_type = "int8"
                try:
                    self._model = WhisperModel(
                        self.model_size,
                        device=self.device,
                        compute_type=self.compute_type,
                        cpu_threads=self.cpu_threads,
                    )
                    return
                except Exception as cpu_exc:
                    raise STTEngineError(
                        f"Không thể tải Faster-Whisper model '{self.model_size}': {cpu_exc}"
                    ) from cpu_exc

            raise STTEngineError(
                f"Không thể tải Faster-Whisper model '{self.model_size}': {exc}"
            ) from exc

    @staticmethod
    def _split_words_into_sentences(
        whisper_segments: list,
        audio_duration: float,
    ) -> list[TranscriptionSegment]:
        """Group word-timestamped tokens into sentence-level spans for diarization."""
        sentences: list[TranscriptionSegment] = []
        buf_words: list[str] = []
        buf_start: Optional[float] = None
        buf_end: float = 0.0

        def _flush() -> None:
            nonlocal buf_words, buf_start, buf_end
            if not buf_words:
                return
            raw_sent = "".join(buf_words).strip()
            cleaned = _clean_hallucinations(raw_sent)
            if cleaned and buf_start is not None:
                sentences.append(
                    TranscriptionSegment(
                        text=cleaned,
                        start=max(0.0, float(buf_start)),
                        end=min(audio_duration, max(float(buf_start) + 0.05, float(buf_end))),
                    )
                )
            buf_words = []
            buf_start = None
            buf_end = 0.0

        for seg in whisper_segments:
            words = getattr(seg, "words", None)
            if not words:
                cleaned = _clean_hallucinations(seg.text or "")
                if cleaned:
                    sentences.append(
                        TranscriptionSegment(
                            text=cleaned,
                            start=max(0.0, float(seg.start)),
                            end=min(audio_duration, max(float(seg.start) + 0.05, float(seg.end))),
                        )
                    )
                continue

            for w in words:
                token = w.word or ""
                if not token:
                    continue
                if buf_start is None:
                    buf_start = float(w.start)
                buf_end = float(w.end)
                buf_words.append(token)
                stripped = token.rstrip()
                if stripped and stripped.endswith(_SENTENCE_END_CHARS):
                    _flush()

        _flush()
        return sentences

    def transcribe(
        self, audio: np.ndarray, split_sentences: bool = False
    ) -> Optional[TranscriptionResult]:
        """Transcribe a 16 kHz mono float32 numpy array with auto language detection.

        When `split_sentences=True`, enables `word_timestamps` so multi-speaker utterances
        can be split into sentence-level spans with accurate audio start/end offsets.
        Returns None if the segment contains no meaningful speech.
        """
        if audio is None or audio.size == 0:
            return None

        if self._model is None:
            self.load_model()

        assert self._model is not None

        if audio.dtype != np.float32:
            audio = audio.astype(np.float32, copy=False)
        if audio.ndim > 1:
            audio = audio.mean(axis=-1).astype(np.float32, copy=False)

        audio_duration = audio.size / 16000.0

        try:
            segments, info = self._model.transcribe(
                audio,
                language=self.language,  # None = auto language detection
                task=self.task,  # "transcribe" or "translate" (-> English)
                beam_size=self.beam_size,
                temperature=0.0,
                vad_filter=False,  # Audio is already segmented by Silero VAD
                condition_on_previous_text=False,
                word_timestamps=split_sentences,
            )

            kept_segments = []
            parts: list[str] = []
            for seg in segments:
                if seg.no_speech_prob is not None and seg.no_speech_prob > self.no_speech_threshold:
                    continue
                cleaned = seg.text.strip()
                if cleaned:
                    kept_segments.append(seg)
                    parts.append(cleaned)

            raw_text = " ".join(parts).strip()
            full_text = _clean_hallucinations(raw_text)
            if not full_text:
                if raw_text:
                    logger.info("[STT filtered noise/loop] %s", raw_text[:80])
                return None
            if full_text != raw_text:
                logger.info("[STT trimmed loop tail] %s -> %s", raw_text[:80], full_text)

            out_language = "en" if self.task == "translate" else (getattr(info, "language", "") or "")
            sent_spans: list[TranscriptionSegment] = []
            if split_sentences:
                sent_spans = self._split_words_into_sentences(kept_segments, audio_duration)
            if not sent_spans:
                sent_spans = [
                    TranscriptionSegment(text=full_text, start=0.0, end=audio_duration)
                ]

            return TranscriptionResult(
                text=full_text,
                language=out_language,
                language_probability=float(getattr(info, "language_probability", 0.0) or 0.0),
                segments=tuple(sent_spans),
            )
        except Exception as exc:
            err_lower = str(exc).lower()
            if self.device == "cuda" and any(
                tok in err_lower for tok in ("cublas", "cudnn", "cuda", "dll", "cannot be loaded")
            ):
                logger.warning(
                    "Lỗi thư viện CUDA khi chạy Whisper (%s). Tự động chuyển về CPU (int8).",
                    exc,
                )
                self.device = "cpu"
                self.compute_type = "int8"
                self.cpu_threads = max(1, min(8, os.cpu_count() or 4))
                self._model = None
                self.load_model()
                return self.transcribe(audio, split_sentences=split_sentences)
            raise STTEngineError(f"Lỗi nhận diện giọng nói (Whisper): {exc}") from exc
