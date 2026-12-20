"""Post-hoc context-aware transcript polisher using Gemini API (BYOK via keyring).

Reads a bilingual transcript file produced by `main.py` (e.g. `gta.txt`, `rdr.txt`,
`doax.txt`), sends dialogue blocks in large batches (default 40 lines/request) so Gemini
sees the FULL conversational context, keeps speaker pronouns consistent, translates idioms
naturally, and saves a clean polished copy without overwriting the original file.

Usage:
    python polish_transcript.py gta.txt
    python polish_transcript.py gta.txt --context "GTA V: Michael & Trevor" --rename "Speaker 1=Michael" "Speaker 2=Trevor"
    python polish_transcript.py doax.txt --output doax_vi_clean.txt --batch-size 40
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

from translator import DEFAULT_MODEL, get_stored_api_key

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("polish_transcript")

# Matches both:
#   [2026-12-19 14:42:11] [Speaker 1] [en] Why do you have his car?
#   [2026-12-19 00:16:19] [ja] 私の名は...
_HEADER_RE = re.compile(
    r"^\[(?P<ts>[^\]]+)\]\s*"
    r"(?:\[(?P<speaker>Speaker\s+\d+|[^\]]+)\]\s*)?"
    r"(?:\[(?P<lang>[a-z]{2,3}(?:-[A-Za-z]+)?)\]\s*)?"
    r"(?P<text>.+)$"
)
_ARROW_RE = re.compile(r"^[→\->]+\s*(.*)$")

SYSTEM_PROMPT = (
    "You are an expert subtitle localizer translating dialogue transcripts into natural, "
    "context-aware Vietnamese. "
    "Use the full conversation context, speaker tags, and any provided context note to keep "
    "Vietnamese pronouns (tôi/anh/mày/tao/cô/ông/em...) consistent and natural. "
    "Translate idioms and slang by meaning (not literally). "
    "Output ONLY a valid JSON array of objects, each with integer `id` and string `vi`. "
    "Do not include markdown code fences, explanations, or extra keys."
)

SYSTEM_PROMPT_FIX_SOURCE = (
    "You are an expert ASR proofreader and subtitle localizer. "
    "Using the full conversation context, speaker tags, and any provided context note:\n"
    "1. Fix ONLY obvious speech-recognition errors in `text` (homophones, wrong kanji/katakana, "
    "misheard proper nouns/slang) and return the corrected line as `src`. "
    "Do NOT invent missing sentences or rewrite correct lines.\n"
    "2. Translate the corrected line into natural, context-aware Vietnamese as `vi`, keeping "
    "pronouns consistent and translating idioms/slang by meaning.\n"
    "Output ONLY a valid JSON array of objects, each with integer `id`, string `src`, and string `vi`. "
    "Do not include markdown code fences, explanations, or extra keys."
)


@dataclass
class TranscriptEntry:
    timestamp: str
    speaker: str
    lang: str
    original: str
    old_translation: str = ""


def parse_transcript(path: Path) -> list[TranscriptEntry]:
    """Parse a bilingual transcript written by main.py into structured entries."""
    lines = path.read_text(encoding="utf-8").splitlines()
    entries: list[TranscriptEntry] = []
    current: Optional[TranscriptEntry] = None

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue

        if current is not None and line.startswith(("→", "->")):
            m_arrow = _ARROW_RE.match(line)
            if m_arrow:
                current.old_translation = m_arrow.group(1).strip()
            entries.append(current)
            current = None
            continue

        m = _HEADER_RE.match(line)
        if m:
            if current is not None:
                entries.append(current)
            speaker = (m.group("speaker") or "").strip()
            lang = (m.group("lang") or "").strip()
            # Handle format `[ts] [en] text` where regex matched [en] into speaker slot
            if not lang and re.fullmatch(r"[a-z]{2,3}", speaker):
                lang = speaker
                speaker = ""
            current = TranscriptEntry(
                timestamp=m.group("ts").strip(),
                speaker=speaker,
                lang=lang,
                original=m.group("text").strip(),
            )
        elif current is not None:
            current.original = f"{current.original} {line}".strip()

    if current is not None:
        entries.append(current)
    return entries


def parse_renames(items: Optional[list[str]]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    if not items:
        return mapping
    for item in items:
        if "=" not in item:
            raise ValueError(f"Định dạng --rename không hợp lệ: '{item}' (dùng 'Speaker 1=Tên').")
        src, dst = item.split("=", 1)
        src_clean = src.strip()
        dst_clean = dst.strip()
        if src_clean and dst_clean:
            mapping[src_clean] = dst_clean
    return mapping


def _extract_json_array(raw_text: str) -> list[dict]:
    """Parse JSON array robustly even if the model wraps it in markdown fences."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        data = json.loads(cleaned)
        if isinstance(data, list):
            return data
    except json.JSONDecodeError:
        pass

    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start != -1 and end != -1 and end > start:
        data = json.loads(cleaned[start : end + 1])
        if isinstance(data, list):
            return data
    raise ValueError("Phản hồi Gemini không phải JSON array hợp lệ.")


def polish_batch(
    client: genai.Client,
    model_name: str,
    batch: list[TranscriptEntry],
    start_id: int,
    context_note: str = "",
    fix_source: bool = False,
    timeout_ms: int = 60000,
) -> tuple[dict[int, str], dict[int, str]]:
    """Translate (and optionally ASR-correct) a batch of transcript lines with full context.

    Returns `(vi_map, src_map)` keyed by 1-based line `id`.
    """
    payload = []
    for offset, entry in enumerate(batch):
        item: dict = {"id": start_id + offset, "text": entry.original}
        if entry.speaker:
            item["speaker"] = entry.speaker
        if entry.lang:
            item["lang"] = entry.lang
        payload.append(item)

    user_parts = []
    if context_note:
        user_parts.append(f"Context: {context_note}")
    instruction = (
        "Fix obvious ASR errors in each line's `text` (`src`) and translate it into natural "
        "Vietnamese subtitle dialogue (`vi`). Keep every `id` exactly as given:\n"
        if fix_source
        else "Translate every line's `text` into natural Vietnamese subtitle dialogue. "
        "Keep every `id` exactly as given:\n"
    )
    user_parts.append(instruction + json.dumps(payload, ensure_ascii=False, indent=2))
    user_prompt = "\n\n".join(user_parts)

    config = genai_types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT_FIX_SOURCE if fix_source else SYSTEM_PROMPT,
        temperature=0.2,
        automatic_function_calling=genai_types.AutomaticFunctionCallingConfig(disable=True),
        http_options=genai_types.HttpOptions(timeout=timeout_ms),
    )

    response = client.models.generate_content(
        model=model_name,
        contents=user_prompt,
        config=config,
    )
    raw = getattr(response, "text", "") or ""
    items = _extract_json_array(raw)

    vi_results: dict[int, str] = {}
    src_results: dict[int, str] = {}
    for obj in items:
        if not isinstance(obj, dict) or "id" not in obj:
            continue
        try:
            line_id = int(obj["id"])
        except (TypeError, ValueError):
            continue
        if obj.get("vi") is not None:
            vi_results[line_id] = str(obj["vi"]).strip()
        if fix_source and obj.get("src") is not None:
            corrected = str(obj["src"]).strip()
            if corrected:
                src_results[line_id] = corrected
    return vi_results, src_results


def format_output(
    entries: list[TranscriptEntry],
    new_translations: dict[int, str],
    new_sources: Optional[dict[int, str]] = None,
) -> str:
    blocks: list[str] = []
    src_map = new_sources or {}
    for idx, entry in enumerate(entries, start=1):
        sp_tag = f" [{entry.speaker}]" if entry.speaker else ""
        lang_tag = f" [{entry.lang}]" if entry.lang else ""
        src_text = src_map.get(idx) or entry.original
        vi = new_translations.get(idx) or entry.old_translation or src_text
        blocks.append(f"[{entry.timestamp}]{sp_tag}{lang_tag} {src_text}\n→ {vi}\n")
    return "\n".join(blocks) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Dịch hậu kỳ toàn bộ file ghi chép hội thoại bằng Gemini API (BYOK)."
    )
    parser.add_argument("input", help="File ghi chép đầu vào (vd: gta.txt, rdr.txt, doax.txt).")
    parser.add_argument(
        "-o",
        "--output",
        default=None,
        help="File đầu ra (mặc định: <tên_file>_polished.txt).",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Model Gemini sử dụng (mặc định: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--context",
        default="",
        help="Ghi chú ngữ cảnh giúp dịch chuẩn hơn (vd: 'GTA V: Michael và Trevor cãi nhau').",
    )
    parser.add_argument(
        "--rename",
        nargs="+",
        default=None,
        help="Đổi tên speaker trước khi dịch (vd: --rename 'Speaker 1=Michael' 'Speaker 2=Trevor').",
    )
    parser.add_argument(
        "--fix-source",
        action="store_true",
        help="Cho phép Gemini sửa luôn các lỗi nghe nhầm/đồng âm rõ ràng ở dòng gốc (không ghi đè file gốc).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=40,
        help="Số dòng hội thoại gửi trong mỗi request Gemini (mặc định: 40).",
    )
    parser.add_argument(
        "--timeout-ms",
        type=int,
        default=60000,
        help="Timeout mỗi request Gemini tính bằng ms (mặc định: 60000).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_path = Path(args.input)
    if not input_path.exists():
        logger.error("Không tìm thấy file đầu vào: %s", input_path)
        return 1

    output_path = (
        Path(args.output)
        if args.output
        else input_path.with_name(f"{input_path.stem}_polished{input_path.suffix}")
    )

    try:
        rename_map = parse_renames(args.rename)
    except ValueError as exc:
        logger.error(str(exc))
        return 1

    entries = parse_transcript(input_path)
    if not entries:
        logger.error("Không đọc được dòng hội thoại nào trong '%s'.", input_path)
        return 1

    for entry in entries:
        if entry.speaker in rename_map:
            entry.speaker = rename_map[entry.speaker]

    api_key = get_stored_api_key()
    if not api_key:
        logger.error(
            "Chưa có Gemini API Key trong Windows Credential Manager. "
            "Hãy chạy `python main.py --engine gemini` để nhập API Key trước."
        )
        return 1

    client = genai.Client(api_key=api_key)
    batch_size = max(1, args.batch_size)
    total = len(entries)
    total_batches = (total + batch_size - 1) // batch_size

    logger.info(
        "Đang dịch hậu kỳ %d dòng (%d request) bằng model '%s'...",
        total,
        total_batches,
        args.model,
    )

    polished_vi: dict[int, str] = {}
    polished_src: dict[int, str] = {}
    for b_idx in range(total_batches):
        start = b_idx * batch_size
        batch = entries[start : start + batch_size]
        logger.info(
            "Batch %d/%d (dòng %d–%d)...",
            b_idx + 1,
            total_batches,
            start + 1,
            start + len(batch),
        )
        try:
            vi_res, src_res = polish_batch(
                client=client,
                model_name=args.model,
                batch=batch,
                start_id=start + 1,
                context_note=args.context,
                fix_source=args.fix_source,
                timeout_ms=args.timeout_ms,
            )
            polished_vi.update(vi_res)
            polished_src.update(src_res)
        except genai_errors.APIError as exc:
            logger.error("Lỗi Gemini API ở batch %d/%d: %s", b_idx + 1, total_batches, exc)
            return 1
        except Exception as exc:
            logger.error("Lỗi khi dịch hậu kỳ batch %d/%d: %s", b_idx + 1, total_batches, exc)
            return 1

    output_text = format_output(entries, polished_vi, polished_src)
    output_path.write_text(output_text, encoding="utf-8")
    if args.fix_source:
        logger.info(
            "Hoàn tất! Đã sửa %d dòng gốc, cập nhật %d/%d bản dịch và lưu tại '%s'.",
            len(polished_src),
            len(polished_vi),
            total,
            output_path,
        )
    else:
        logger.info(
            "Hoàn tất! Đã cập nhật %d/%d dòng và lưu tại '%s'.",
            len(polished_vi),
            total,
            output_path,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
