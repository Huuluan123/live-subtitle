"""Entry point and multi-threaded pipeline controller for AI Live Subtitle (Windows - BYOK).

Connects:
  AudioListener (WASAPI Loopback + Silero VAD)
    -> audio_queue
  STTWorker (Faster-Whisper)
    -> text_queue
  TranslationWorker (Gemini 2.5 Flash streaming via google-genai)
    -> pyqtSignal (thread-safe queued delivery)
  SubtitleOverlay + SubtitleTrayIcon (PyQt6 main thread)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
import logging
import queue
import signal
import sys
import threading
import time
from typing import Optional

import numpy as np
from PyQt6.QtCore import QObject, Qt, QTimer, pyqtSignal, pyqtSlot
from PyQt6.QtWidgets import QApplication

from audio_listener import AudioListener
from diarizer import DiarizerError, OnlineSpeakerDiarizer
from local_translator import (
    DEFAULT_CT2_REPO,
    LocalNLLBTranslator,
    LocalTranslatorError,
)
from overlay_ui import ApiKeyDialog, SubtitleOverlay, SubtitleTrayIcon
from pivot_translator import (
    DEFAULT_EN_VI_SOURCE,
    DEFAULT_JA_EN_SOURCE,
    PivotTranslator,
    PivotTranslatorError,
)
from stt_engine import STTEngine, STTEngineError, TranscriptionResult
from translator import (
    DEFAULT_MODEL,
    GeminiTranslator,
    InvalidAPIKeyError,
    MissingAPIKeyError,
    NetworkError,
    TranslatorError,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("live_subtitle.log", encoding="utf-8"),
    ],
)
logger = logging.getLogger("live_subtitle")


def _drain_queue(q: queue.Queue) -> None:
    while True:
        try:
            q.get_nowait()
        except queue.Empty:
            break


class SubtitlePipeline(QObject):
    """Runs audio capture, Whisper STT, and Gemini translation on background threads.

    Emits thread-safe pyqtSignals for the PyQt6 UI layer.
    """

    subtitle_updated = pyqtSignal(str, str)  # (translated_text, original_text)
    status_changed = pyqtSignal(str, bool)  # (message, is_error)
    api_key_issue = pyqtSignal(str)  # (reason)

    def __init__(
        self,
        whisper_model: str = "small",
        whisper_device: str = "cpu",
        source_language: Optional[str] = None,
        whisper_translate: bool = False,
        silence_duration: float = 0.45,
        max_speech_duration: float = 5.0,
        engine: str = "pivot",
        local_device: str = "cpu",
        gemini_model: str = DEFAULT_MODEL,
        local_model: str = DEFAULT_CT2_REPO,
        ja_en_model: str = DEFAULT_JA_EN_SOURCE,
        en_vi_model: str = DEFAULT_EN_VI_SOURCE,
        diarize: bool = True,
        speaker_threshold: float = 0.55,
        num_speakers: Optional[int] = None,
        output_file: Optional[str] = "translations.txt",
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self._stop_event = threading.Event()
        self._paused = False
        self._pause_lock = threading.Lock()
        self._file_lock = threading.Lock()
        self._seq_lock = threading.Lock()
        self._next_seq = 0
        self._latest_displayed_seq = 0
        self._engine = engine.strip().lower()
        self._diarize = diarize
        self._speaker_threshold = speaker_threshold
        self._num_speakers = num_speakers
        self._output_file = output_file.strip() if output_file and output_file.strip() else None
        self._api_key_notified = False
        # Session buffer for global post-hoc speaker clustering on shutdown
        self._session_records: list[dict] = []
        self._file_start_offset: Optional[int] = None
        if self._output_file:
            try:
                import os

                self._file_start_offset = (
                    os.path.getsize(self._output_file)
                    if os.path.exists(self._output_file)
                    else 0
                )
            except OSError:
                self._file_start_offset = None

        self._audio_queue: queue.Queue[Optional[np.ndarray]] = queue.Queue(maxsize=4)
        self._text_queue: queue.Queue[
            Optional[tuple[int, str, str, str, Optional[np.ndarray], float]]
        ] = queue.Queue(maxsize=16)

        self._listener = AudioListener(
            audio_queue=self._audio_queue,
            silence_duration=silence_duration,
            max_speech_duration=max_speech_duration,
            on_status=lambda msg: self.status_changed.emit(msg, False),
            on_error=lambda msg: self.status_changed.emit(msg, True),
        )
        self._stt = STTEngine(
            model_size=whisper_model,
            device=whisper_device,
            language=source_language,
            task="translate" if whisper_translate else "transcribe",
        )
        self._diarizer: Optional[OnlineSpeakerDiarizer] = (
            OnlineSpeakerDiarizer(similarity_threshold=speaker_threshold)
            if diarize
            else None
        )
        if self._engine == "pivot":
            self._translator = PivotTranslator(
                ja_en_source=ja_en_model,
                en_vi_source=en_vi_model,
                device=local_device,
            )
        elif self._engine == "local":
            self._translator = LocalNLLBTranslator(model_repo=local_model)
        else:
            self._translator = GeminiTranslator(model_name=gemini_model)

        self._stt_thread: Optional[threading.Thread] = None
        self._translate_thread: Optional[threading.Thread] = None
        self._translate_pool: Optional[concurrent.futures.ThreadPoolExecutor] = None

    @property
    def engine(self) -> str:
        return self._engine

    @property
    def has_api_key(self) -> bool:
        return self._translator.has_api_key

    def start(self) -> None:
        """Start background worker threads without blocking the Qt UI thread."""
        self._stop_event.clear()
        workers = 1 if self._engine in ("pivot", "local") else 3
        self._translate_pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=workers, thread_name_prefix="TranslateWorker"
        )

        self._stt_thread = threading.Thread(
            target=self._stt_worker, name="STTWorkerThread", daemon=True
        )
        self._translate_thread = threading.Thread(
            target=self._translation_worker, name="TranslationWorkerThread", daemon=True
        )
        self._stt_thread.start()
        self._translate_thread.start()
        self._listener.start()

    def stop(self) -> None:
        """Gracefully stop audio capture and all worker threads."""
        self._stop_event.set()
        self._listener.stop(timeout=2.5)

        _drain_queue(self._audio_queue)
        _drain_queue(self._text_queue)
        try:
            self._audio_queue.put_nowait(None)
        except queue.Full:
            pass
        try:
            self._text_queue.put_nowait(None)
        except queue.Full:
            pass

        if self._stt_thread is not None and self._stt_thread.is_alive():
            self._stt_thread.join(timeout=3.0)
        if self._translate_thread is not None and self._translate_thread.is_alive():
            self._translate_thread.join(timeout=3.0)
        if self._translate_pool is not None:
            self._translate_pool.shutdown(wait=False, cancel_futures=True)
            self._translate_pool = None

        self._finalize_session_speakers()

    def set_enabled(self, enabled: bool) -> None:
        with self._pause_lock:
            self._paused = not enabled
        self._listener.set_paused(not enabled)
        if not enabled:
            _drain_queue(self._audio_queue)
            _drain_queue(self._text_queue)
            self.status_changed.emit("Đã tạm dừng phụ đề.", False)
        else:
            self.status_changed.emit("Đã bật phụ đề.", False)

    def update_api_key(self, api_key: str) -> None:
        self._translator.update_api_key(api_key)
        self._api_key_notified = False
        self.status_changed.emit("Đã lưu Gemini API Key thành công.", False)

    def clear_api_key(self) -> None:
        self._translator.clear_api_key()
        self._api_key_notified = False
        self.status_changed.emit("Đã xóa Gemini API Key.", False)

    def _is_paused(self) -> bool:
        with self._pause_lock:
            return self._paused

    @staticmethod
    def _format_entry(
        timestamp: str,
        original_text: str,
        translated_text: str,
        source_lang: str = "",
        speaker: str = "",
    ) -> str:
        speaker_tag = f" [{speaker}]" if speaker else ""
        lang_tag = f" [{source_lang}]" if source_lang else ""
        return (
            f"[{timestamp}]{speaker_tag}{lang_tag} {original_text}\n"
            f"→ {translated_text}\n\n"
        )

    def _save_translation(
        self,
        seq_id: int,
        original_text: str,
        translated_text: str,
        source_lang: str = "",
        speaker: str = "",
        embedding: Optional[np.ndarray] = None,
        duration: float = 0.0,
    ) -> None:
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._file_lock:
            self._session_records.append(
                {
                    "seq_id": seq_id,
                    "timestamp": timestamp,
                    "source_lang": source_lang,
                    "original": original_text,
                    "translated": translated_text,
                    "speaker": speaker,
                    "embedding": embedding,
                    "duration": duration,
                }
            )
            if not self._output_file:
                return
            entry = self._format_entry(
                timestamp, original_text, translated_text, source_lang, speaker
            )
            try:
                with open(self._output_file, "a", encoding="utf-8") as f:
                    f.write(entry)
            except OSError as exc:
                logger.error("Không thể ghi file kết quả dịch '%s': %s", self._output_file, exc)

    def _finalize_session_speakers(self) -> None:
        """Re-cluster all captured speaker embeddings globally once on shutdown."""
        if not self._diarize or not self._output_file:
            return

        with self._file_lock:
            if not self._session_records:
                return
            records = sorted(self._session_records, key=lambda r: r["seq_id"])

        embeddings = [r["embedding"] for r in records]
        durations = [r["duration"] for r in records]
        if not any(e is not None for e in embeddings):
            return

        labels = OnlineSpeakerDiarizer.cluster_session(
            embeddings=embeddings,
            durations=durations,
            similarity_threshold=self._speaker_threshold,
            num_speakers=self._num_speakers,
        )
        unique_count = len(set(labels))
        logger.info(
            "Đã gom cụm hậu kỳ %d câu thoại thành %d người nói (%s).",
            len(records),
            unique_count,
            self._output_file,
        )

        # Preserve any earlier content that was already in the output file before this session
        with self._file_lock:
            try:
                prefix_bytes = b""
                if self._file_start_offset and self._file_start_offset > 0:
                    with open(self._output_file, "rb") as f:
                        prefix_bytes = f.read(self._file_start_offset)
                session_text = "".join(
                    self._format_entry(
                        r["timestamp"],
                        r["original"],
                        r["translated"],
                        r["source_lang"],
                        lbl,
                    )
                    for r, lbl in zip(records, labels)
                )
                with open(self._output_file, "wb") as f:
                    if prefix_bytes:
                        f.write(prefix_bytes)
                    f.write(session_text.encode("utf-8"))
            except OSError as exc:
                logger.error(
                    "Không thể cập nhật nhãn người nói hậu kỳ cho '%s': %s",
                    self._output_file,
                    exc,
                )

    def _stt_worker(self) -> None:
        if self._diarizer is not None:
            try:
                self._diarizer.load_model()
            except DiarizerError as exc:
                logger.warning("Tắt phân biệt người nói (%s).", exc)
                self.status_changed.emit(str(exc), True)
                self._diarizer = None
                self._diarize = False

        self.status_changed.emit(
            f"Đang tải Whisper ({self._stt.model_size} / {self._stt.device})...", False
        )
        try:
            self._stt.load_model()
            self.status_changed.emit(
                f"Whisper sẵn sàng ({self._stt.model_size} - {self._stt.device}/{self._stt.compute_type}).",
                False,
            )
        except STTEngineError as exc:
            self.status_changed.emit(str(exc), True)
            return

        while not self._stop_event.is_set():
            try:
                audio_chunk = self._audio_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            if audio_chunk is None or self._stop_event.is_set():
                break

            if self._is_paused():
                continue

            t0 = time.monotonic()
            try:
                result = self._stt.transcribe(audio_chunk, split_sentences=self._diarize)
            except STTEngineError as exc:
                logger.error("STT error: %s", exc)
                self.status_changed.emit(str(exc), True)
                continue
            stt_elapsed = time.monotonic() - t0

            if result is None or not result.text:
                continue

            spans = result.segments or ()
            if not spans:
                spans_list = [(result.text, 0.0, audio_chunk.size / 16000.0)]
            else:
                spans_list = [(s.text, s.start, s.end) for s in spans]

            for seg_text, seg_start, seg_end in spans_list:
                speaker = ""
                embedding: Optional[np.ndarray] = None
                seg_dur = max(0.0, float(seg_end - seg_start))
                if self._diarizer is not None:
                    s_idx = max(0, int(seg_start * 16000))
                    e_idx = min(audio_chunk.size, max(s_idx + 1, int(seg_end * 16000)))
                    seg_audio = audio_chunk[s_idx:e_idx]
                    seg_dur = seg_audio.size / 16000.0
                    embedding = self._diarizer.extract_embedding(seg_audio)
                    speaker = self._diarizer.identify(seg_audio, embedding=embedding)

                speaker_log = f" [{speaker}]" if speaker else ""
                logger.info(
                    "[STT %s %.2fs (audio %.2fs)]%s %s",
                    result.language or "?",
                    stt_elapsed,
                    seg_dur,
                    speaker_log,
                    seg_text,
                )

                with self._seq_lock:
                    self._next_seq += 1
                    seq_id = self._next_seq

                if self._text_queue.full():
                    try:
                        self._text_queue.get_nowait()
                    except queue.Empty:
                        pass
                try:
                    self._text_queue.put_nowait(
                        (seq_id, speaker, seg_text, result.language, embedding, seg_dur)
                    )
                except queue.Full:
                    pass

    def _emit_if_current(self, seq_id: int, translated: str, original: str) -> None:
        if self._is_paused() or self._stop_event.is_set():
            return
        with self._seq_lock:
            if seq_id < self._latest_displayed_seq:
                return
            self._latest_displayed_seq = seq_id
        self.subtitle_updated.emit(translated, original)

    def _translate_single(
        self,
        seq_id: int,
        speaker: str,
        original_text: str,
        source_lang: str,
        embedding: Optional[np.ndarray] = None,
        duration: float = 0.0,
    ) -> None:
        if self._is_paused() or self._stop_event.is_set():
            return

        display_original = f"[{speaker}] {original_text}" if speaker else original_text

        if not self._translator.has_api_key:
            self._emit_if_current(seq_id, original_text, f"[{speaker}]" if speaker else "")
            if not self._api_key_notified:
                self._api_key_notified = True
                self.status_changed.emit(
                    "Chưa có Gemini API Key — đang hiển thị văn bản gốc.", True
                )
                self.api_key_issue.emit("Chưa cấu hình Gemini API Key.")
            return

        t0 = time.monotonic()
        try:
            translated = self._translator.translate_stream(
                text=original_text,
                source_lang=source_lang,
                on_chunk=lambda partial: self._emit_if_current(seq_id, partial, display_original),
            )
            tr_elapsed = time.monotonic() - t0
            self._emit_if_current(seq_id, translated, display_original)
            self._save_translation(
                seq_id,
                original_text,
                translated,
                source_lang,
                speaker=speaker,
                embedding=embedding,
                duration=duration,
            )
            sp_tag = f" [{speaker}]" if speaker else ""
            logger.info("[VI #%d %.2fs]%s %s", seq_id, tr_elapsed, sp_tag, translated)

        except MissingAPIKeyError as exc:
            logger.error("Gemini missing key: %s", exc)
            self._emit_if_current(seq_id, original_text, "")
            self.status_changed.emit(str(exc), True)
            if not self._api_key_notified:
                self._api_key_notified = True
                self.api_key_issue.emit(str(exc))

        except InvalidAPIKeyError as exc:
            logger.error("Gemini invalid key: %s", exc)
            self._emit_if_current(seq_id, original_text, "")
            self.status_changed.emit(str(exc), True)
            if not self._api_key_notified:
                self._api_key_notified = True
                self.api_key_issue.emit(str(exc))

        except NetworkError as exc:
            logger.error("Gemini network error: %s", exc)
            self._emit_if_current(seq_id, original_text, "")
            self.status_changed.emit(str(exc), True)

        except (TranslatorError, LocalTranslatorError, PivotTranslatorError) as exc:
            logger.error("Translation error (%s): %s", self._engine, exc)
            self._emit_if_current(seq_id, original_text, "")
            self.status_changed.emit(str(exc), True)

    def _translation_worker(self) -> None:
        if self._engine == "pivot" and isinstance(self._translator, PivotTranslator):
            self.status_changed.emit("Đang tải bộ dịch Pivot (JA→EN→VI int8)...", False)
            try:
                self._translator.load_model()
                self.status_changed.emit("Bộ dịch Pivot (JA→EN→VI int8) sẵn sàng.", False)
            except PivotTranslatorError as exc:
                logger.error("Pivot translator load error: %s", exc)
                self.status_changed.emit(str(exc), True)
        elif self._engine == "local" and isinstance(self._translator, LocalNLLBTranslator):
            self.status_changed.emit("Đang tải model dịch offline (NLLB-200 int8)...", False)
            try:
                self._translator.load_model()
                self.status_changed.emit("Bộ dịch offline (NLLB-200 int8) sẵn sàng.", False)
            except LocalTranslatorError as exc:
                logger.error("Local translator load error: %s", exc)
                self.status_changed.emit(str(exc), True)

        while not self._stop_event.is_set():
            try:
                queued = self._text_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            if queued is None or self._stop_event.is_set():
                break

            if self._is_paused():
                continue

            seq_id, speaker, original_text, source_lang, embedding, seg_dur = queued
            pool = self._translate_pool
            if pool is not None:
                pool.submit(
                    self._translate_single,
                    seq_id,
                    speaker,
                    original_text,
                    source_lang,
                    embedding,
                    seg_dur,
                )
            else:
                self._translate_single(
                    seq_id, speaker, original_text, source_lang, embedding, seg_dur
                )


class MainController(QObject):
    """Coordinates PyQt6 UI components and SubtitlePipeline on the main thread."""

    def __init__(self, app: QApplication, args: argparse.Namespace) -> None:
        super().__init__()
        self._app = app
        self._dialog_open = False

        self.overlay = SubtitleOverlay(auto_clear_ms=args.clear_ms, show_original=True)
        self.tray = SubtitleTrayIcon()
        self.pipeline = SubtitlePipeline(
            whisper_model=args.model,
            whisper_device=args.device,
            source_language=args.lang,
            whisper_translate=args.whisper_translate,
            silence_duration=args.silence,
            max_speech_duration=args.max_speech,
            engine=args.engine,
            local_device=args.local_device,
            gemini_model=args.gemini_model,
            local_model=args.local_model,
            ja_en_model=args.ja_en_model,
            en_vi_model=args.en_vi_model,
            diarize=not args.no_diarize,
            speaker_threshold=args.speaker_threshold,
            num_speakers=args.num_speakers,
            output_file=args.output,
        )

        # Cross-thread pipeline signals -> UI slots (explicitly queued)
        self.pipeline.subtitle_updated.connect(
            self.overlay.update_subtitle, Qt.ConnectionType.QueuedConnection
        )
        self.pipeline.status_changed.connect(
            self.overlay.show_status, Qt.ConnectionType.QueuedConnection
        )
        self.pipeline.api_key_issue.connect(
            self._on_api_key_issue, Qt.ConnectionType.QueuedConnection
        )

        # Tray menu signals -> controller/overlay/pipeline
        self.tray.toggle_subtitles_requested.connect(self._on_toggle_subtitles)
        self.tray.toggle_original_requested.connect(self.overlay.set_show_original)
        self.tray.api_key_dialog_requested.connect(lambda: self.open_api_key_dialog())
        self.tray.clear_subtitle_requested.connect(self.overlay.clear_subtitle)
        self.tray.quit_requested.connect(self.shutdown)

    def start(self) -> None:
        self.overlay.show()
        self.tray.show()
        self.pipeline.start()

        if self.pipeline.engine == "gemini" and not self.pipeline.has_api_key:
            # Prompt for BYOK API key shortly after event loop starts
            QTimer.singleShot(
                400,
                lambda: self.open_api_key_dialog(
                    notice="Vui lòng nhập Gemini API Key để bật dịch tự động sang tiếng Việt."
                ),
            )

    @pyqtSlot(bool)
    def _on_toggle_subtitles(self, enabled: bool) -> None:
        self.overlay.set_subtitles_enabled(enabled)
        self.pipeline.set_enabled(enabled)

    @pyqtSlot(str)
    def _on_api_key_issue(self, reason: str) -> None:
        self.open_api_key_dialog(notice=reason)

    def open_api_key_dialog(self, notice: Optional[str] = None) -> None:
        if self._dialog_open:
            return
        self._dialog_open = True
        try:
            dialog = ApiKeyDialog(
                has_existing_key=self.pipeline.has_api_key,
                notice=notice,
            )
            if dialog.exec() == ApiKeyDialog.DialogCode.Accepted:
                if dialog.deleted:
                    self.pipeline.clear_api_key()
                elif dialog.api_key:
                    try:
                        self.pipeline.update_api_key(dialog.api_key)
                    except Exception as exc:
                        self.overlay.show_status(f"Lỗi lưu API Key: {exc}", True)
        finally:
            self._dialog_open = False

    @pyqtSlot()
    def shutdown(self) -> None:
        logger.info("Đang tắt AI Live Subtitle...")
        self.pipeline.stop()
        self.tray.hide()
        self.overlay.close()
        self._app.quit()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="AI Live Subtitle (Windows - BYOK)")
    parser.add_argument(
        "--model",
        default="small",
        choices=["tiny", "base", "small", "medium", "large-v3"],
        help="Kích thước model Faster-Whisper (mặc định: small).",
    )
    parser.add_argument(
        "--device",
        default="cpu",
        choices=["auto", "cpu", "cuda"],
        help="Thiết bị chạy Faster-Whisper (mặc định: cpu để 0 MB VRAM khi chơi game).",
    )
    parser.add_argument(
        "--local-device",
        default="cpu",
        choices=["auto", "cpu", "cuda"],
        help="Thiết bị chạy bộ dịch offline Pivot (mặc định: cpu để 0 MB VRAM khi chơi game).",
    )
    parser.add_argument(
        "--lang",
        default="auto",
        help="Ngôn ngữ nguồn cố định cho Whisper, vd: ja, en, zh, ko (mặc định: auto).",
    )
    parser.add_argument(
        "--whisper-translate",
        action="store_true",
        help="Dùng Whisper dịch thẳng âm thanh sang tiếng Anh rồi chuyển sang tiếng Việt (giảm lỗi Kanji/Hiragana và nhanh hơn với NLLB local).",
    )
    parser.add_argument(
        "--silence",
        type=float,
        default=0.45,
        help="Thời gian ngắt nghỉ (giây) để cắt câu VAD (mặc định: 0.45).",
    )
    parser.add_argument(
        "--max-speech",
        type=float,
        default=5.0,
        help="Độ dài tối đa (giây) của một đoạn âm thanh trước khi ép gửi dịch (mặc định: 5.0).",
    )
    parser.add_argument(
        "--engine",
        default="pivot",
        choices=["pivot", "local", "gemini"],
        help="Bộ máy dịch: pivot (JA→EN→VI chuyên biệt, mặc định), local (NLLB-200), hoặc gemini.",
    )
    parser.add_argument(
        "--ja-en-model",
        default=DEFAULT_JA_EN_SOURCE,
        help=f"Model chuyên dịch Nhật→Anh cho chế độ pivot (mặc định: {DEFAULT_JA_EN_SOURCE}).",
    )
    parser.add_argument(
        "--en-vi-model",
        default=DEFAULT_EN_VI_SOURCE,
        help=f"Model chuyên dịch Anh→Việt cho chế độ pivot (mặc định: {DEFAULT_EN_VI_SOURCE}).",
    )
    parser.add_argument(
        "--local-model",
        default=DEFAULT_CT2_REPO,
        help=f"Repo Hugging Face model CTranslate2 offline khi --engine local (mặc định: {DEFAULT_CT2_REPO}).",
    )
    parser.add_argument(
        "--gemini-model",
        default=DEFAULT_MODEL,
        help=f"Model Gemini sử dụng khi --engine gemini (mặc định: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--clear-ms",
        type=int,
        default=8000,
        help="Tự động ẩn phụ đề sau số mili-giây không có câu mới (mặc định: 8000).",
    )
    parser.add_argument(
        "--output",
        default="translations.txt",
        help="File lưu các câu dịch thành công (mặc định: translations.txt). Để rỗng để tắt.",
    )
    parser.add_argument(
        "--no-diarize",
        action="store_true",
        help="Tắt tính năng tự phân biệt người nói [Speaker 1], [Speaker 2]...",
    )
    parser.add_argument(
        "--speaker-threshold",
        type=float,
        default=0.55,
        help="Ngưỡng cosine similarity khi gom cụm người nói (mặc định: 0.55).",
    )
    parser.add_argument(
        "--num-speakers",
        type=int,
        default=None,
        help="Ép số lượng người nói khi gom cụm hậu kỳ lúc tắt (vd: --num-speakers 2).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    app = QApplication(sys.argv)
    app.setApplicationName("AI Live Subtitle")
    app.setQuitOnLastWindowClosed(False)

    controller = MainController(app, args)

    # Allow clean Ctrl+C termination when launched from a terminal
    signal.signal(signal.SIGINT, lambda *_: controller.shutdown())
    sigint_timer = QTimer()
    sigint_timer.start(250)
    sigint_timer.timeout.connect(lambda: None)

    controller.start()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
