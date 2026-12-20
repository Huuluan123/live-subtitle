"""On-device Hub-and-Spoke Pivot Translator (JA -> EN -> VI and EN -> VI).

Uses two specialized, compact CTranslate2 INT8 models:
  - Stage 1 (ja -> en): staka/fugumt-ja-en (or Helsinki-NLP/opus-mt-ja-en)
  - Stage 2 (en -> vi): VietAI/envit5-translation

Defaults to CPU (0 MB VRAM) so it never competes with games on limited-VRAM GPUs,
supports optional CUDA via CTranslate2, and includes an in-memory LRU cache for
instant (0.00s) repeated game dialogue lines.
"""

from __future__ import annotations

import ctypes
import logging
import os
import re
import shutil
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Callable, Optional

import ctranslate2
import sentencepiece as spm
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

logger = logging.getLogger(__name__)

DEFAULT_JA_EN_SOURCE = "staka/fugumt-ja-en"
DEFAULT_EN_VI_SOURCE = "VietAI/envit5-translation"

DEFAULT_MODELS_DIR = Path(__file__).resolve().parent / "models"
DEFAULT_JA_EN_DIR = DEFAULT_MODELS_DIR / "ja-en-ct2-int8"
DEFAULT_EN_VI_DIR = DEFAULT_MODELS_DIR / "en-vi-ct2-int8"

_ENVIT5_PREFIX_RE = re.compile(r"^\s*(?:vi|en)\s*:\s*", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<\s*/?\s*[a-zA-Z][^>]*>")
_MULTI_SENT_SPLIT_RE = re.compile(r"(?<=[.!?！？])\s+")


def _strip_html_tags(text: str) -> str:
    """Remove stray subtitle HTML tags (e.g. '< i > ... < / i >') emitted by EnViT5."""
    cleaned = _HTML_TAG_RE.sub("", text)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


class PivotTranslatorError(RuntimeError):
    """Raised when a pivot CT2 model fails to convert, load, or translate."""


def _register_nvidia_dll_dirs() -> None:
    """Expose pip-installed NVIDIA CUDA DLL folders (Windows) before loading cublas/cudnn."""
    if os.name != "nt":
        return
    import sys

    base = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    if not base.is_dir():
        return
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


def _resolve_ct2_device(device: str) -> tuple[str, str]:
    req = (device or "cpu").strip().lower()
    has_cuda = _has_cuda_runtime()
    if req == "auto":
        if has_cuda:
            return "cuda", "int8_float16"
        return "cpu", "int8"
    if req == "cuda":
        if has_cuda:
            return "cuda", "int8_float16"
        logger.warning(
            "CUDA thiếu thư viện runtime (cublas64_12.dll); tự động chuyển Pivot về CPU (int8). "
            "Để dùng GPU RTX 4050, chạy: pip install nvidia-cublas-cu12 nvidia-cudnn-cu12"
        )
    return "cpu", "int8"


class _SentencePieceVocabShim:
    """Minimal tokenizer shim around SentencePiece for legacy T5 repos like VietAI/envit5."""

    pad_token = "<pad>"
    eos_token = "</s>"
    unk_token = "<unk>"

    def __init__(self, sp_model_path: str) -> None:
        self._sp = spm.SentencePieceProcessor(model_file=sp_model_path)

    def get_vocab(self) -> dict[str, int]:
        return {self._sp.id_to_piece(i): i for i in range(self._sp.get_piece_size())}

    def convert_ids_to_tokens(self, ids):
        if isinstance(ids, int):
            return self._sp.id_to_piece(ids)
        return [self._sp.id_to_piece(i) for i in ids]


def ensure_ct2_model(
    source_repo: str,
    output_dir: Path,
    quantization: str = "int8",
) -> Path:
    """Convert a Hugging Face seq2seq model to CTranslate2 INT8 once if not yet present."""
    model_bin = output_dir / "model.bin"
    if model_bin.exists():
        return output_dir

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = output_dir.parent / f".tmp_{output_dir.name}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)

    logger.info("Đang tải & chuyển đổi '%s' sang CTranslate2 (%s)...", source_repo, quantization)
    try:
        from ctranslate2.converters import TransformersConverter

        sp_file_ref: list[Optional[str]] = [None]

        class _SafeTransformersConverter(TransformersConverter):
            def load_tokenizer(self, tokenizer_class, model_name_or_path, **kwargs):
                try:
                    return super().load_tokenizer(tokenizer_class, model_name_or_path, **kwargs)
                except Exception as tok_exc:
                    logger.warning(
                        "AutoTokenizer gặp lỗi với '%s' (%s); dùng trực tiếp spiece.model.",
                        model_name_or_path,
                        tok_exc,
                    )
                    sp_path = hf_hub_download(repo_id=str(model_name_or_path), filename="spiece.model")
                    sp_file_ref[0] = sp_path
                    return _SentencePieceVocabShim(sp_path)

        converter = _SafeTransformersConverter(source_repo)
        converter.convert(str(tmp_dir), quantization=quantization, force=True)

        # Save tokenizer assets locally so runtime works 100% offline
        if sp_file_ref[0] is not None:
            shutil.copy2(sp_file_ref[0], tmp_dir / "spiece.model")
        else:
            tokenizer = AutoTokenizer.from_pretrained(source_repo)
            tokenizer.save_pretrained(str(tmp_dir))

        if output_dir.exists():
            shutil.rmtree(output_dir, ignore_errors=True)
        tmp_dir.rename(output_dir)
        logger.info("Đã tạo xong model CTranslate2 INT8 tại '%s'.", output_dir)
        return output_dir
    except Exception as exc:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        raise PivotTranslatorError(
            f"Không thể tải/chuyển đổi model '{source_repo}' sang CTranslate2: {exc}"
        ) from exc


class _CT2Stage:
    """Single CTranslate2 seq2seq translation stage (MarianMT or T5)."""

    def __init__(
        self,
        source_repo: str,
        model_dir: Path,
        device: str = "cpu",
        intra_threads: int = 8,
        beam_size: int = 4,
        input_prefix: str = "",
        strip_lang_prefix: bool = False,
    ) -> None:
        self.source_repo = source_repo
        self.model_dir = model_dir
        self.device, self.compute_type = _resolve_ct2_device(device)
        self.intra_threads = intra_threads
        self.beam_size = beam_size
        self.input_prefix = input_prefix
        self.strip_lang_prefix = strip_lang_prefix

        self._translator: Optional[ctranslate2.Translator] = None
        self._tokenizer = None
        self._sp: Optional[spm.SentencePieceProcessor] = None

    @property
    def is_loaded(self) -> bool:
        return self._translator is not None and (
            self._tokenizer is not None or self._sp is not None
        )

    def load(self) -> None:
        if self.is_loaded:
            return
        local_dir = ensure_ct2_model(self.source_repo, self.model_dir, quantization="int8")
        sp_path = local_dir / "spiece.model"
        if sp_path.exists():
            self._sp = spm.SentencePieceProcessor(model_file=str(sp_path))
        else:
            self._tokenizer = AutoTokenizer.from_pretrained(str(local_dir), local_files_only=True)
        try:
            self._translator = ctranslate2.Translator(
                str(local_dir),
                device=self.device,
                compute_type=self.compute_type,
                intra_threads=self.intra_threads if self.device == "cpu" else 0,
            )
        except Exception as exc:
            if self.device == "cuda":
                logger.warning("Khởi tạo CT2 CUDA thất bại (%s); chuyển về CPU (int8).", exc)
                self.device = "cpu"
                self.compute_type = "int8"
                self._translator = ctranslate2.Translator(
                    str(local_dir),
                    device="cpu",
                    compute_type="int8",
                    intra_threads=self.intra_threads,
                )
            else:
                raise

    def _encode(self, text: str) -> list[str]:
        prompt = f"{self.input_prefix}{text}" if self.input_prefix else text
        if self._sp is not None:
            return self._sp.encode(prompt, out_type=str) + ["</s>"]
        assert self._tokenizer is not None
        input_ids = self._tokenizer.encode(prompt, add_special_tokens=True)
        return self._tokenizer.convert_ids_to_tokens(input_ids)

    def _decode(self, hyp_tokens: list[str]) -> str:
        if self._sp is not None:
            clean_tokens = [t for t in hyp_tokens if t not in ("</s>", "<pad>")]
            decoded = self._sp.decode(clean_tokens).strip()
        else:
            assert self._tokenizer is not None
            out_ids = self._tokenizer.convert_tokens_to_ids(hyp_tokens)
            decoded = self._tokenizer.decode(out_ids, skip_special_tokens=True).strip()

        if self.strip_lang_prefix and decoded:
            decoded = _ENVIT5_PREFIX_RE.sub("", decoded).strip()
            decoded = _strip_html_tags(decoded)
        return decoded

    def translate_batch_texts(self, texts: list[str]) -> list[str]:
        if not texts:
            return []
        if not self.is_loaded:
            self.load()
        assert self._translator is not None

        src_batch = [self._encode(t) for t in texts]
        try:
            results = self._translator.translate_batch(
                src_batch,
                beam_size=self.beam_size,
                max_decoding_length=192,
                no_repeat_ngram_size=3,
            )
        except Exception as exc:
            err_lower = str(exc).lower()
            if self.device == "cuda" and any(
                tok in err_lower for tok in ("cublas", "cudnn", "cuda", "dll", "cannot be loaded")
            ):
                logger.warning(
                    "Lỗi thư viện CUDA trong bộ dịch Pivot (%s). Tự động chuyển '%s' về CPU (int8).",
                    exc,
                    self.source_repo,
                )
                self.device = "cpu"
                self.compute_type = "int8"
                self._translator = None
                self._translator = ctranslate2.Translator(
                    str(self.model_dir),
                    device="cpu",
                    compute_type="int8",
                    intra_threads=self.intra_threads,
                )
                results = self._translator.translate_batch(
                    src_batch,
                    beam_size=self.beam_size,
                    max_decoding_length=192,
                    no_repeat_ngram_size=3,
                )
            else:
                raise

        return [
            self._decode(r.hypotheses[0] if r.hypotheses else [])
            for r in results
        ]

    def translate(self, text: str) -> str:
        return self.translate_batch_texts([text])[0]


class PivotTranslator:
    """Thread-safe 2-stage JA -> EN -> VI (and EN -> VI) offline translator with LRU cache."""

    def __init__(
        self,
        ja_en_source: str = DEFAULT_JA_EN_SOURCE,
        en_vi_source: str = DEFAULT_EN_VI_SOURCE,
        ja_en_dir: Path = DEFAULT_JA_EN_DIR,
        en_vi_dir: Path = DEFAULT_EN_VI_DIR,
        device: str = "cpu",
        beam_size: int = 4,
        intra_threads: int = 0,
        cache_size: int = 512,
        skip_if_vietnamese: bool = True,
    ) -> None:
        self.ja_en_source = ja_en_source
        self.en_vi_source = en_vi_source
        self.skip_if_vietnamese = skip_if_vietnamese
        self._cache_size = max(0, cache_size)
        self._threads = (
            intra_threads if intra_threads > 0 else max(1, min(8, os.cpu_count() or 4))
        )

        is_envit5 = "envit5" in en_vi_source.lower()
        self._ja_en = _CT2Stage(
            source_repo=ja_en_source,
            model_dir=Path(ja_en_dir),
            device=device,
            intra_threads=self._threads,
            beam_size=beam_size,
        )
        self._en_vi = _CT2Stage(
            source_repo=en_vi_source,
            model_dir=Path(en_vi_dir),
            device=device,
            intra_threads=self._threads,
            beam_size=beam_size,
            input_prefix="en: " if is_envit5 else "",
            strip_lang_prefix=is_envit5,
        )

        self._load_lock = threading.Lock()
        self._cache_lock = threading.Lock()
        self._cache: OrderedDict[tuple[str, str], str] = OrderedDict()

    @property
    def has_api_key(self) -> bool:
        return True

    @property
    def model_name(self) -> str:
        return f"{self.ja_en_source} + {self.en_vi_source}"

    @property
    def is_loaded(self) -> bool:
        return self._ja_en.is_loaded and self._en_vi.is_loaded

    def update_api_key(self, api_key: str) -> None:
        pass

    def clear_api_key(self) -> None:
        pass

    def load_model(self) -> None:
        """Load both JA->EN and EN->VI CTranslate2 INT8 models."""
        if self.is_loaded:
            return
        with self._load_lock:
            if self.is_loaded:
                return
            try:
                self._ja_en.load()
                self._en_vi.load()
                logger.info(
                    "Bộ dịch Pivot sẵn sàng (%s [%s] + %s [%s]).",
                    self.ja_en_source,
                    self._ja_en.device,
                    self.en_vi_source,
                    self._en_vi.device,
                )
            except PivotTranslatorError:
                raise
            except Exception as exc:
                raise PivotTranslatorError(
                    f"Không thể khởi tạo bộ dịch Pivot: {exc}"
                ) from exc

    def _cache_get(self, key: tuple[str, str]) -> Optional[str]:
        if self._cache_size <= 0:
            return None
        with self._cache_lock:
            val = self._cache.get(key)
            if val is not None:
                self._cache.move_to_end(key)
            return val

    def _cache_put(self, key: tuple[str, str], value: str) -> None:
        if self._cache_size <= 0:
            return
        with self._cache_lock:
            self._cache[key] = value
            self._cache.move_to_end(key)
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)

    @staticmethod
    def _looks_english(text: str) -> bool:
        ascii_letters = sum(1 for ch in text if ch.isascii() and ch.isalpha())
        non_ascii_letters = sum(1 for ch in text if not ch.isascii() and ch.isalpha())
        return ascii_letters >= 4 and non_ascii_letters == 0

    def translate_stream(
        self,
        text: str,
        source_lang: Optional[str] = None,
        on_chunk: Optional[Callable[[str], None]] = None,
    ) -> str:
        """Translate Japanese or English text into Vietnamese offline with LRU caching."""
        cleaned = text.strip()
        if not cleaned:
            return ""

        lang = (source_lang or "").strip().lower()
        if self.skip_if_vietnamese and lang.startswith("vi"):
            if on_chunk:
                on_chunk(cleaned)
            return cleaned

        # If Whisper locked --lang ja but picked up English lyrics/speech, skip JA->EN
        is_english = lang.startswith("en") or self._looks_english(cleaned)
        cache_key = ("en" if is_english else (lang or "ja"), cleaned)

        cached = self._cache_get(cache_key)
        if cached is not None:
            if on_chunk:
                on_chunk(cached)
            return cached

        if not self.is_loaded:
            self.load_model()

        try:
            if is_english:
                # Split multi-sentence inputs so EnViT5 translates every clause in one batch
                parts = [p.strip() for p in _MULTI_SENT_SPLIT_RE.split(cleaned) if p.strip()]
                if len(parts) > 1:
                    outs = self._en_vi.translate_batch_texts(parts)
                    translated = " ".join(o for o in outs if o).strip()
                else:
                    translated = self._en_vi.translate(cleaned)
            else:
                english = self._ja_en.translate(cleaned)
                if english:
                    parts = [p.strip() for p in _MULTI_SENT_SPLIT_RE.split(english) if p.strip()]
                    if len(parts) > 1:
                        outs = self._en_vi.translate_batch_texts(parts)
                        translated = " ".join(o for o in outs if o).strip()
                    else:
                        translated = self._en_vi.translate(english)
                else:
                    translated = ""

            final_text = translated or cleaned
            self._cache_put(cache_key, final_text)

            if on_chunk:
                on_chunk(final_text)
            return final_text
        except PivotTranslatorError:
            raise
        except Exception as exc:
            raise PivotTranslatorError(f"Lỗi dịch Pivot (JA/EN -> VI): {exc}") from exc

    def translate(self, text: str, source_lang: Optional[str] = None) -> str:
        return self.translate_stream(text=text, source_lang=source_lang, on_chunk=None)
