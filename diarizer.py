"""Lightweight on-device Speaker Diarization using WeSpeaker ResNet34-LM (ONNX).

Runs 100% on CPU (0 MB VRAM, ~25 MB model) using `onnxruntime` and `torchaudio`
already installed in `.venv`. Extracts 256-dim speaker voiceprints ("timbre") and
performs online cosine-similarity clustering to assign stable `Speaker 1`, `Speaker 2`,
... labels across a conversation.
"""

from __future__ import annotations

import logging
import os
import shutil
import threading
from pathlib import Path
from typing import Optional

import numpy as np
import onnxruntime as ort
import torch
import torchaudio.compliance.kaldi as kaldi
from huggingface_hub import hf_hub_download

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
DEFAULT_SPEAKER_REPO = "Wespeaker/wespeaker-voxceleb-resnet34-LM"
DEFAULT_SPEAKER_FILENAME = "voxceleb_resnet34_LM.onnx"
DEFAULT_SPEAKER_PATH = (
    Path(__file__).resolve().parent / "models" / "speaker_embedding" / DEFAULT_SPEAKER_FILENAME
)


class DiarizerError(RuntimeError):
    """Raised when the speaker embedding model fails to load or run."""


class OnlineSpeakerDiarizer:
    """Assigns consistent `Speaker N` labels to 16 kHz mono audio segments via cosine clustering."""

    def __init__(
        self,
        model_path: Path = DEFAULT_SPEAKER_PATH,
        repo_id: str = DEFAULT_SPEAKER_REPO,
        filename: str = DEFAULT_SPEAKER_FILENAME,
        similarity_threshold: float = 0.58,
        min_audio_duration: float = 0.35,
        min_new_speaker_duration: float = 0.0,
        max_speakers: int = 8,
        intra_threads: int = 0,
    ) -> None:
        self.model_path = Path(model_path)
        self.repo_id = repo_id
        self.filename = filename
        self.similarity_threshold = similarity_threshold
        self.min_audio_duration = min_audio_duration
        self.min_new_speaker_duration = min_new_speaker_duration
        self.max_speakers = max(1, max_speakers)
        self._threads = (
            intra_threads if intra_threads > 0 else max(1, min(4, os.cpu_count() or 2))
        )

        self._lock = threading.Lock()
        self._session: Optional[ort.InferenceSession] = None
        self._input_name = "feats"

        # List of [normalized_centroid_vec, count]
        self._clusters: list[tuple[np.ndarray, int]] = []
        self._last_label: str = "Speaker 1"

    @property
    def is_loaded(self) -> bool:
        return self._session is not None

    def reset_speakers(self) -> None:
        """Clear accumulated speaker voiceprints (starts fresh from Speaker 1)."""
        with self._lock:
            self._clusters.clear()
            self._last_label = "Speaker 1"

    def _ensure_model(self) -> Path:
        if self.model_path.exists():
            return self.model_path

        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        logger.info("Đang tải model phân biệt người nói '%s' (~25 MB)...", self.repo_id)
        try:
            downloaded = hf_hub_download(repo_id=self.repo_id, filename=self.filename)
            shutil.copy2(downloaded, self.model_path)
            return self.model_path
        except Exception as exc:
            raise DiarizerError(
                f"Không thể tải model phân biệt người nói '{self.repo_id}': {exc}"
            ) from exc

    def load_model(self) -> None:
        if self.is_loaded:
            return
        with self._lock:
            if self.is_loaded:
                return
            try:
                path = self._ensure_model()
                opts = ort.SessionOptions()
                opts.intra_op_num_threads = self._threads
                opts.inter_op_num_threads = 1
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

                session = ort.InferenceSession(
                    str(path),
                    sess_options=opts,
                    providers=["CPUExecutionProvider"],
                )
                self._input_name = session.get_inputs()[0].name
                self._session = session
                logger.info("Bộ phân biệt người nói sẵn sàng (%s, CPU).", path.name)
            except DiarizerError:
                raise
            except Exception as exc:
                raise DiarizerError(f"Không thể khởi tạo ONNX Speaker Diarizer: {exc}") from exc

    def _extract_embedding(self, audio: np.ndarray) -> Optional[np.ndarray]:
        if audio is None or audio.size == 0:
            return None
        if audio.size < int(self.min_audio_duration * SAMPLE_RATE):
            return None

        if not self.is_loaded:
            self.load_model()
        assert self._session is not None

        if audio.dtype != np.float32:
            audio = audio.astype(np.float32, copy=False)

        # WeSpeaker expects Kaldi-style 80-dim log-mel fbank on 16-bit PCM scale
        waveform = torch.from_numpy(audio).unsqueeze(0) * 32768.0
        try:
            fbank = kaldi.fbank(
                waveform,
                num_mel_bins=80,
                frame_length=25,
                frame_shift=10,
                dither=0.0,
                sample_frequency=float(SAMPLE_RATE),
                window_type="hamming",
                use_energy=False,
            )
        except Exception as exc:
            logger.debug("Không tính được fbank cho đoạn audio ngắn: %s", exc)
            return None

        if fbank.shape[0] < 10:
            return None

        # Cepstral Mean Normalization (CMN)
        fbank = fbank - fbank.mean(dim=0, keepdim=True)
        feats = fbank.unsqueeze(0).numpy().astype(np.float32, copy=False)

        emb = self._session.run(None, {self._input_name: feats})[0][0]
        norm = float(np.linalg.norm(emb))
        if norm <= 1e-8 or not np.isfinite(norm):
            return None
        return (emb / norm).astype(np.float32, copy=False)

    def extract_embedding(self, audio: np.ndarray) -> Optional[np.ndarray]:
        """Public helper returning a unit-normalized 256-dim voiceprint (or None if too short)."""
        return self._extract_embedding(audio)

    @staticmethod
    def cluster_session(
        embeddings: list[Optional[np.ndarray]],
        durations: list[float],
        similarity_threshold: float = 0.55,
        min_core_duration: float = 1.2,
        num_speakers: Optional[int] = None,
        max_speakers: int = 8,
    ) -> list[str]:
        """Post-hoc agglomerative cosine clustering across an entire recording session.

        1. Builds clusters exclusively from clear "core" utterances (`duration >= min_core_duration`),
           so coughs/grunts/short fragments can never poison or fragment speaker clusters.
        2. Merges the closest cluster pair iteratively (average-linkage / centroid cosine)
           until either `num_speakers` is reached (if given) or no pair meets `similarity_threshold`.
        3. Assigns short/missing utterances to the nearest cluster (or nearest previous label).
        """
        n = len(embeddings)
        if n == 0:
            return []

        core_indices = [
            i
            for i in range(n)
            if embeddings[i] is not None and durations[i] >= min_core_duration
        ]
        # Fallback: if the whole session only has short utterances, use all valid embeddings
        if not core_indices:
            core_indices = [i for i in range(n) if embeddings[i] is not None]
        if not core_indices:
            return ["Speaker 1"] * n

        # Initialize one cluster per core utterance
        clusters: list[list[int]] = [[idx] for idx in core_indices]
        centroids: list[np.ndarray] = [embeddings[idx].copy() for idx in core_indices]

        def _update_centroid(member_ids: list[int]) -> np.ndarray:
            vec = np.sum([embeddings[i] for i in member_ids], axis=0)
            norm = float(np.linalg.norm(vec))
            return (vec / norm).astype(np.float32) if norm > 1e-8 else embeddings[member_ids[0]]

        target_k = max(1, num_speakers) if num_speakers and num_speakers > 0 else None

        while len(clusters) > 1:
            if target_k is not None and len(clusters) <= target_k:
                break

            # Pairwise cosine similarity matrix via single BLAS matmul
            mat = np.stack(centroids, axis=0)
            sim = mat @ mat.T
            np.fill_diagonal(sim, -2.0)

            flat_idx = int(np.argmax(sim))
            i, j = divmod(flat_idx, len(clusters))
            best_sim = float(sim[i, j])

            # Stop merging once no pair is close enough (unless forcing target_k or max_speakers)
            if target_k is None and len(clusters) <= max_speakers and best_sim < similarity_threshold:
                break

            if i > j:
                i, j = j, i
            clusters[i].extend(clusters[j])
            centroids[i] = _update_centroid(clusters[i])
            del clusters[j]
            del centroids[j]

        # Order speaker IDs by first appearance in the transcript for clean reading
        ordered = sorted(zip(clusters, centroids), key=lambda pair: min(pair[0]))
        final_centroids = [c for _, c in ordered]

        labels: list[str] = [""] * n
        for speaker_num, (member_ids, _) in enumerate(ordered, start=1):
            label = f"Speaker {speaker_num}"
            for idx in member_ids:
                labels[idx] = label

        # Assign non-core (short) utterances to the closest final speaker centroid
        last_label = labels[0] or "Speaker 1"
        for i in range(n):
            if labels[i]:
                last_label = labels[i]
                continue
            emb = embeddings[i]
            if emb is not None and final_centroids:
                scores = [float(np.dot(emb, c)) for c in final_centroids]
                best_k = int(np.argmax(scores))
                labels[i] = f"Speaker {best_k + 1}"
            else:
                labels[i] = last_label
            last_label = labels[i]

        return labels

    def identify(
        self, audio: np.ndarray, embedding: Optional[np.ndarray] = None
    ) -> str:
        """Return a stable label such as 'Speaker 1', 'Speaker 2', ... for the segment.

        Short segments (< `min_new_speaker_duration`) are matched against existing speakers
        but never spawn a brand-new speaker cluster, preventing phantom speakers from laughs,
        grunts, or split fragments.
        """
        duration = (audio.size / SAMPLE_RATE) if (audio is not None and audio.size > 0) else 0.0
        emb = embedding if embedding is not None else self._extract_embedding(audio)
        if emb is None:
            return self._last_label

        can_spawn_new = duration >= self.min_new_speaker_duration

        with self._lock:
            if not self._clusters:
                self._clusters.append((emb, 1))
                self._last_label = "Speaker 1"
                return self._last_label

            scores = [float(np.dot(emb, centroid)) for centroid, _ in self._clusters]
            best_idx = int(np.argmax(scores))
            best_score = scores[best_idx]

            if (
                best_score >= self.similarity_threshold
                or len(self._clusters) >= self.max_speakers
                or not can_spawn_new
            ):
                centroid, count = self._clusters[best_idx]
                # Only adapt the running centroid when the match is confident enough
                if best_score >= self.similarity_threshold:
                    weight = min(count, 20)
                    updated = centroid * weight + emb
                    u_norm = float(np.linalg.norm(updated))
                    if u_norm > 1e-8:
                        self._clusters[best_idx] = (
                            (updated / u_norm).astype(np.float32),
                            count + 1,
                        )
                self._last_label = f"Speaker {best_idx + 1}"
            else:
                self._clusters.append((emb, 1))
                self._last_label = f"Speaker {len(self._clusters)}"
                logger.info(
                    "Phát hiện %s mới (best_sim=%.2f < %.2f, dur=%.2fs)",
                    self._last_label,
                    best_score,
                    self.similarity_threshold,
                    duration,
                )

            return self._last_label
