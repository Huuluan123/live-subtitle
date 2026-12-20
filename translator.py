"""Gemini API translator with secure Windows Credential Manager (keyring) storage.

Uses the google-genai SDK with gemini-2.5-flash and streaming output for low-latency
live Vietnamese subtitles. API keys are never hardcoded.
"""

from __future__ import annotations

import logging
import threading
from typing import Callable, Optional

import keyring
from keyring.errors import PasswordDeleteError
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

logger = logging.getLogger(__name__)

KEYRING_SERVICE = "AILiveSubtitle"
KEYRING_USERNAME = "gemini_api_key"
DEFAULT_MODEL = "gemini-3.5-flash-lite"

SYSTEM_INSTRUCTION = (
    "Translate to concise, natural Vietnamese subtitles. "
    "Output ONLY the Vietnamese translation. "
    "No notes, no parentheses, no explanations, no quotes. "
    "Keep foreign proper nouns accurate; do not replace them with Vietnamese place names."
)

REQUEST_TIMEOUT_MS = 20000  # Avoid spurious 504 DEADLINE_EXCEEDED on slow Gemini spikes


class TranslatorError(RuntimeError):
    """Base exception for translation failures."""


class MissingAPIKeyError(TranslatorError):
    """Raised when no Gemini API Key is configured in keyring."""


class InvalidAPIKeyError(TranslatorError):
    """Raised when Gemini rejects the configured API Key."""


class NetworkError(TranslatorError):
    """Raised when Gemini API cannot be reached due to network issues."""


def get_stored_api_key() -> Optional[str]:
    """Retrieve the Gemini API key from Windows Credential Manager via keyring."""
    try:
        key = keyring.get_password(KEYRING_SERVICE, KEYRING_USERNAME)
        return key.strip() if key and key.strip() else None
    except Exception as exc:
        logger.warning("Không thể đọc API Key từ Windows Credential Manager: %s", exc)
        return None


def save_api_key(api_key: str) -> None:
    """Store the Gemini API key securely in Windows Credential Manager via keyring."""
    cleaned = api_key.strip()
    if not cleaned:
        raise ValueError("API Key không được để trống.")
    try:
        keyring.set_password(KEYRING_SERVICE, KEYRING_USERNAME, cleaned)
    except Exception as exc:
        raise TranslatorError(
            f"Không thể lưu API Key vào Windows Credential Manager: {exc}"
        ) from exc


def delete_api_key() -> None:
    """Delete the stored Gemini API key from Windows Credential Manager."""
    try:
        keyring.delete_password(KEYRING_SERVICE, KEYRING_USERNAME)
    except PasswordDeleteError:
        pass
    except Exception as exc:
        raise TranslatorError(
            f"Không thể xóa API Key khỏi Windows Credential Manager: {exc}"
        ) from exc


def has_stored_api_key() -> bool:
    return get_stored_api_key() is not None


class GeminiTranslator:
    """Thread-safe Gemini translator using google-genai SDK."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        skip_if_vietnamese: bool = True,
    ) -> None:
        self.model_name = model_name
        self.skip_if_vietnamese = skip_if_vietnamese
        self._lock = threading.Lock()
        self._client: Optional[genai.Client] = None
        self._api_key: Optional[str] = None
        self._use_system_instruction = True
        self._load_client_from_keyring()

    def _load_client_from_keyring(self) -> None:
        key = get_stored_api_key()
        with self._lock:
            self._api_key = key
            self._client = genai.Client(api_key=key) if key else None

    @property
    def has_api_key(self) -> bool:
        with self._lock:
            return bool(self._api_key)

    def update_api_key(self, api_key: str) -> None:
        """Persist a new API key to keyring and rebuild the Gemini client."""
        cleaned = api_key.strip()
        save_api_key(cleaned)
        with self._lock:
            self._api_key = cleaned
            self._client = genai.Client(api_key=cleaned)

    def clear_api_key(self) -> None:
        """Remove stored API key and clear the active Gemini client."""
        delete_api_key()
        with self._lock:
            self._api_key = None
            self._client = None

    def _get_client(self) -> genai.Client:
        with self._lock:
            if self._client is None:
                key = get_stored_api_key()
                if not key:
                    raise MissingAPIKeyError(
                        "Chưa có Gemini API Key. Hãy nhập API Key từ biểu tượng khay hệ thống."
                    )
                self._api_key = key
                self._client = genai.Client(api_key=key)
            return self._client

    @staticmethod
    def _build_config(use_system_instruction: bool = True) -> genai_types.GenerateContentConfig:
        kwargs: dict = {
            "temperature": 0.1,
            "max_output_tokens": 256,
            "automatic_function_calling": genai_types.AutomaticFunctionCallingConfig(
                disable=True
            ),
            "http_options": genai_types.HttpOptions(timeout=REQUEST_TIMEOUT_MS),
        }
        if use_system_instruction:
            kwargs["system_instruction"] = SYSTEM_INSTRUCTION
        return genai_types.GenerateContentConfig(**kwargs)

    @staticmethod
    def _classify_api_error(exc: genai_errors.APIError) -> TranslatorError:
        code = getattr(exc, "code", None)
        message = str(exc)
        upper_msg = message.upper()

        if (
            code in (401, 403)
            or "API_KEY_INVALID" in upper_msg
            or "API KEY NOT VALID" in upper_msg
            or "PERMISSION_DENIED" in upper_msg
            or "UNAUTHENTICATED" in upper_msg
        ):
            return InvalidAPIKeyError(
                "Gemini API Key không hợp lệ hoặc bị từ chối. Vui lòng cập nhật lại API Key."
            )

        if code == 404 or "NOT_FOUND" in upper_msg:
            return TranslatorError(
                "Model Gemini không khả dụng (404). Hãy thử chạy với --gemini-model khác."
            )

        if code == 504 or "DEADLINE_EXCEEDED" in upper_msg:
            return TranslatorError(
                "Gemini API phản hồi quá chậm (504 timeout)."
            )

        if code == 429 or "RESOURCE_EXHAUSTED" in upper_msg or "QUOTA" in upper_msg:
            return TranslatorError(
                "Đã vượt giới hạn gọi Gemini API (429). Đang chờ trước khi thử lại."
            )

        short_msg = message if len(message) <= 140 else message[:137] + "..."
        return TranslatorError(f"Lỗi Gemini API ({code or 'unknown'}): {short_msg}")

    @staticmethod
    def _is_network_exception(exc: BaseException) -> bool:
        if isinstance(exc, (ConnectionError, TimeoutError, OSError)):
            return True
        name = type(exc).__name__.lower()
        module = type(exc).__module__.lower()
        if "httpx" in module or "httpcore" in module or "urllib" in module:
            return True
        return any(
            token in name
            for token in ("connect", "timeout", "network", "dns", "ssl", "remoteprotocol")
        )

    def translate_stream(
        self,
        text: str,
        source_lang: Optional[str] = None,
        on_chunk: Optional[Callable[[str], None]] = None,
    ) -> str:
        """Translate text to natural Vietnamese using Gemini streaming API.

        Calls `on_chunk(partial_translation)` as chunks arrive for live UI updates.
        """
        cleaned = text.strip()
        if not cleaned:
            return ""

        if self.skip_if_vietnamese and source_lang and source_lang.lower().startswith("vi"):
            if on_chunk:
                on_chunk(cleaned)
            return cleaned

        client = self._get_client()
        config = self._build_config(use_system_instruction=self._use_system_instruction)
        prompt = (
            cleaned
            if self._use_system_instruction
            else f"{SYSTEM_INSTRUCTION}\n\n{cleaned}"
        )

        accumulated: list[str] = []
        try:
            stream = client.models.generate_content_stream(
                model=self.model_name,
                contents=prompt,
                config=config,
            )
            for chunk in stream:
                part_text = getattr(chunk, "text", None)
                if part_text:
                    accumulated.append(part_text)
                    if on_chunk:
                        on_chunk("".join(accumulated).strip())

            result = "".join(accumulated).strip()
            return result or cleaned
        except genai_errors.APIError as exc:
            if (
                self._use_system_instruction
                and getattr(exc, "code", None) == 400
                and "system_instruction" in str(exc).lower()
            ):
                logger.info(
                    "Thử lại %s không dùng system_instruction (400 INVALID_ARGUMENT)...",
                    self.model_name,
                )
                self._use_system_instruction = False
                return self.translate_stream(
                    text=cleaned, source_lang=source_lang, on_chunk=on_chunk
                )
            raise self._classify_api_error(exc) from exc
        except TranslatorError:
            raise
        except Exception as exc:
            if self._is_network_exception(exc):
                raise NetworkError(
                    "Mất kết nối mạng khi gọi Gemini API. Kiểm tra Internet của bạn."
                ) from exc
            raise TranslatorError(f"Lỗi dịch thuật không xác định: {exc}") from exc

    def translate(self, text: str, source_lang: Optional[str] = None) -> str:
        """Non-streaming convenience wrapper returning the final Vietnamese translation."""
        return self.translate_stream(text=text, source_lang=source_lang, on_chunk=None)
