"""On-device neural machine translator powered by NLLB-200 distilled 600M (CTranslate2 INT8).

Runs 100% locally on CPU using libraries already installed with faster-whisper
(`ctranslate2`, `tokenizers`, `huggingface_hub`) with no API key required and ~50-250ms latency.
"""

from __future__ import annotations

import logging
import os
import threading
from pathlib import Path
from typing import Callable, Optional

import ctranslate2
from huggingface_hub import hf_hub_download, snapshot_download
from tokenizers import Tokenizer

logger = logging.getLogger(__name__)

DEFAULT_CT2_REPO = "JustFrederik/nllb-200-distilled-600M-ct2-int8"
TOKENIZER_REPO = "facebook/nllb-200-distilled-600M"
TARGET_LANG_FLORES = "vie_Latn"

# Whisper ISO-639-1 language code -> FLORES-200 code used by NLLB-200
WHISPER_TO_FLORES: dict[str, str] = {
    "ja": "jpn_Jpan",
    "en": "eng_Latn",
    "zh": "zho_Hans",
    "ko": "kor_Hang",
    "fr": "fra_Latn",
    "de": "deu_Latn",
    "es": "spa_Latn",
    "it": "ita_Latn",
    "pt": "por_Latn",
    "ru": "rus_Cyrl",
    "th": "tha_Thai",
    "id": "ind_Latn",
    "ms": "zsm_Latn",
    "vi": "vie_Latn",
    "ar": "arb_Arab",
    "hi": "hin_Deva",
    "nl": "nld_Latn",
    "pl": "pol_Latn",
    "tr": "tur_Latn",
    "uk": "ukr_Cyrl",
    "sv": "swe_Latn",
    "tl": "tgl_Latn",
}


class LocalTranslatorError(RuntimeError):
    """Raised when the local NLLB-200 model fails to download, load, or translate."""


class LocalNLLBTranslator:
    """Thread-safe on-device translator using CTranslate2 INT8 NLLB-200 distilled 600M."""

    def __init__(
        self,
        model_repo: str = DEFAULT_CT2_REPO,
        tokenizer_repo: str = TOKENIZER_REPO,
        target_lang: str = TARGET_LANG_FLORES,
        default_source_lang: str = "jpn_Jpan",
        beam_size: int = 4,
        use_english_pivot: bool = True,
        intra_threads: int = 0,
        skip_if_vietnamese: bool = True,
    ) -> None:
        self.model_repo = model_repo
        self.tokenizer_repo = tokenizer_repo
        self.target_lang = target_lang
        self.default_source_lang = default_source_lang
        self.beam_size = beam_size
        self.use_english_pivot = use_english_pivot
        self.skip_if_vietnamese = skip_if_vietnamese
        self.intra_threads = (
            intra_threads
            if intra_threads > 0
            else max(1, min(8, os.cpu_count() or 4))
        )

        self._lock = threading.Lock()
        self._translator: Optional[ctranslate2.Translator] = None
        self._tokenizer: Optional[Tokenizer] = None
        self._eos_token = "</s>"

    @property
    def has_api_key(self) -> bool:
        # Local model never needs an API key
        return True

    @property
    def model_name(self) -> str:
        return self.model_repo

    @property
    def is_loaded(self) -> bool:
        return self._translator is not None and self._tokenizer is not None

    def update_api_key(self, api_key: str) -> None:
        pass

    def clear_api_key(self) -> None:
        pass

    def load_model(self) -> None:
        """Download (if needed) and load the CTranslate2 INT8 model and fast tokenizer."""
        if self.is_loaded:
            return

        with self._lock:
            if self.is_loaded:
                return

            logger.info(
                "Đang tải model dịch offline '%s' (CTranslate2 int8, %d luồng)...",
                self.model_repo,
                self.intra_threads,
            )
            try:
                model_dir = Path(
                    snapshot_download(
                        repo_id=self.model_repo,
                        allow_patterns=[
                            "model.bin",
                            "config.json",
                            "shared_vocabulary.*",
                            "vocabulary.*",
                            "tokenizer.json",
                        ],
                    )
                )

                tokenizer_path = model_dir / "tokenizer.json"
                if not tokenizer_path.exists():
                    logger.info(
                        "Tải tokenizer.json từ '%s'...", self.tokenizer_repo
                    )
                    tokenizer_path = Path(
                        hf_hub_download(
                            repo_id=self.tokenizer_repo,
                            filename="tokenizer.json",
                        )
                    )

                tokenizer = Tokenizer.from_file(str(tokenizer_path))
                translator = ctranslate2.Translator(
                    str(model_dir),
                    device="cpu",
                    compute_type="int8",
                    intra_threads=self.intra_threads,
                )

                self._tokenizer = tokenizer
                self._translator = translator
                logger.info("Model dịch offline sẵn sàng (%s).", self.model_repo)
            except Exception as exc:
                raise LocalTranslatorError(
                    f"Không thể tải hoặc khởi tạo model dịch offline '{self.model_repo}': {exc}"
                ) from exc

    def _to_flores(self, source_lang: Optional[str]) -> str:
        if not source_lang:
            return self.default_source_lang
        code = source_lang.strip().lower()
        if code in WHISPER_TO_FLORES:
            return WHISPER_TO_FLORES[code]
        # Accept direct FLORES-200 code if passed
        if "_" in source_lang:
            return source_lang.strip()
        return self.default_source_lang

    def _translate_once(self, text: str, src_flores: str, tgt_flores: str) -> str:
        """Run a single NLLB-200 CTranslate2 beam-search translation pass."""
        assert self._tokenizer is not None and self._translator is not None

        # NLLB input format: [src_lang_token, ...subword_tokens, </s>]
        encoded = self._tokenizer.encode(text, add_special_tokens=False)
        src_tokens = [src_flores] + encoded.tokens + [self._eos_token]

        results = self._translator.translate_batch(
            [src_tokens],
            target_prefix=[[tgt_flores]],
            beam_size=self.beam_size,
            max_decoding_length=192,
            no_repeat_ngram_size=3,
            length_penalty=1.0,
        )

        out_tokens = results[0].hypotheses[0] if results and results[0].hypotheses else []
        if out_tokens and out_tokens[0] == tgt_flores:
            out_tokens = out_tokens[1:]
        if out_tokens and out_tokens[-1] == self._eos_token:
            out_tokens = out_tokens[:-1]

        token_ids = [
            tid
            for tok in out_tokens
            if (tid := self._tokenizer.token_to_id(tok)) is not None
        ]
        return self._tokenizer.decode(token_ids, skip_special_tokens=True).strip()

    def translate_stream(
        self,
        text: str,
        source_lang: Optional[str] = None,
        on_chunk: Optional[Callable[[str], None]] = None,
    ) -> str:
        """Translate text locally into natural Vietnamese and invoke on_chunk with the result.

        Uses an English pivot (src -> eng_Latn -> vie_Latn) for non-English sources,
        which substantially improves Japanese/Korean/Chinese -> Vietnamese accuracy.
        """
        cleaned = text.strip()
        if not cleaned:
            return ""

        if self.skip_if_vietnamese and source_lang and source_lang.lower().startswith("vi"):
            if on_chunk:
                on_chunk(cleaned)
            return cleaned

        if not self.is_loaded:
            self.load_model()

        src_flores = self._to_flores(source_lang)

        try:
            if (
                self.use_english_pivot
                and src_flores not in ("eng_Latn", self.target_lang)
                and self.target_lang != "eng_Latn"
            ):
                english = self._translate_once(cleaned, src_flores, "eng_Latn")
                translated = (
                    self._translate_once(english, "eng_Latn", self.target_lang)
                    if english
                    else ""
                )
            else:
                translated = self._translate_once(cleaned, src_flores, self.target_lang)

            final_text = translated or cleaned

            if on_chunk:
                on_chunk(final_text)
            return final_text
        except Exception as exc:
            raise LocalTranslatorError(f"Lỗi dịch offline (NLLB): {exc}") from exc

    def translate(self, text: str, source_lang: Optional[str] = None) -> str:
        """Convenience wrapper returning the translated Vietnamese text."""
        return self.translate_stream(text=text, source_lang=source_lang, on_chunk=None)
