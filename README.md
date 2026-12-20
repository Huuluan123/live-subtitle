# AI Live Subtitle & Bilingual Transcript Assistant

A **Windows desktop tool** that captures system audio, drafts offline Vietnamese subtitles with automatic speaker labeling (**`0 MB VRAM`** on CPU by default), and optionally polishes the full transcript in context using **Gemini API (BYOK)**.

Built as a practical **2-stage Human-in-the-Loop workflow** for games, visual novels, videos, and conversations without existing subtitles — reducing manual transcription and rough-draft translation work.

---

## Features

- **System Audio Capture (Windows WASAPI Loopback):** Non-blocking callback capture via `PyAudioWPatch` with **Silero VAD (ONNX)** silence filtering (`torch 2.16+` compatible).
- **Local Speech-to-Text (`Faster-Whisper`):** Multi-core CPU (`int8`, auto up to 8 threads) or optional CUDA (`float16`), with word-level timestamps and repetition-loop trimming.
- **Offline Hub-and-Spoke Pivot Translation (`CTranslate2 INT8`):**
  - Default `pivot` engine: **`staka/fugumt-ja-en` (`61.8 MB`)** + **`VietAI/envit5-translation` (`265.7 MB`)** — total **`327.5 MB`**, ~**`0.12–0.27s`/line** on CPU.
  - Built-in **LRU cache (512 entries)** for instant (`0.000s`) repeated game voice lines.
  - Multi-sentence batching (prevents dropped clauses) and HTML subtitle-tag cleanup.
  - Also includes optional `local` (`NLLB-200 600M INT8`) and `gemini` (`google-genai` streaming BYOK) engines.
- **On-Device Speaker Diarization (`WeSpeaker ResNet34-LM ONNX`, `25.3 MB`):** Assigns provisional labels live and performs **global post-hoc agglomerative cosine clustering** on exit (`Thoát` or `Ctrl+C`) to produce consistent `[Speaker 1]`, `[Speaker 2]` labels.
- **Transparent Click-Through Overlay:** PyQt6 overlay that stays on top without capturing mouse clicks or focus, controlled from the **`CC`** System Tray icon.
- **Batch Context Polishing (`polish_transcript.py`):** Sends ~40 lines per Gemini request (instead of 1 line at a time) to preserve full conversational context, rename speakers (`--rename`), keep pronouns consistent, translate idioms naturally, and optionally fix obvious ASR errors (`--fix-source`).

---

## Benchmark Summary

Measured on a Windows 11 laptop (16-core CPU, RTX 4050 Laptop 45W / 6GB VRAM):

| Pipeline Configuration | Device / VRAM | Avg STT | Avg Translation | Notes |
|---|---|---:|---:|---|
| Whisper `small` (4 threads) + Gemini live | CPU / `0 MB` | `6.77s` | `~9.94s` *(incl. queue)* | Sequential bottleneck, frequent `504` spikes |
| Whisper `small` (8 threads) + NLLB-200 600M pivot | CPU / `0 MB` | `~1.42s` | `~0.87s` | 100% offline (`612.7 MB`) |
| **Whisper `small` + Pivot (`FuguMT` + `EnViT5`)** | **CPU / `0 MB`** | **`~1.42s`** | **`~0.25s`** *(ja)* / **`~0.12s`** *(en)* | **Default — gaming-safe (`327.5 MB`)** |
| **Whisper `medium` + Pivot (`FuguMT` + `EnViT5`)** | **GPU / `~2 GB`** | **`~0.60s`** | **`~0.16s`** *(cache `0.00s`)* | Best real-time offline accuracy & speed |

---

## Example Output

Curated before/after samples are included in [`examples/`](examples/):

- [`examples/gta.txt`](examples/gta.txt) → [`examples/gta_polished.txt`](examples/gta_polished.txt) *(English dialogue, speaker diarization + `--rename` + context polishing)*
- [`examples/jojo.txt`](examples/jojo.txt) → [`examples/jojo_polished.txt`](examples/jojo_polished.txt) *(Japanese monologue, speaker diarization + `--fix-source` + context polishing)*

Example from `examples/jojo.txt` → `examples/jojo_polished.txt`:

```text
# Stage 1 — Offline Capture (main.py --lang ja)
[2026-12-20 09:50:18] [Speaker 1] [ja] 私の名はキライオシカゲ 年齢33歳
→ Tên tôi là kirai deer. Tôi 33 tuổi.

# Stage 2 — Batch Polish (polish_transcript.py --fix-source --rename ...)
[2026-12-20 09:50:18] [Kira] [ja] 私の名はキライオシカゲ 年齢33歳
→ Tên tôi là Kira Yoshikage, 33 tuổi.
```

---

## Installation

### Prerequisites
- Windows 11
- Python 3.11+
- *(Optional)* Gemini API key from [Google AI Studio](https://aistudio.google.com/apikey) for `--engine gemini` or `polish_transcript.py`

### Setup
```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

*(Optional)* To enable RTX/CUDA acceleration for `Faster-Whisper` and `CTranslate2`:
```powershell
pip install nvidia-cublas-cu12 nvidia-cudnn-cu12
```

> Local models downloaded/converted into `models/` are automatically excluded by `.gitignore`.

---

## Usage

### 1. Live Capture, Overlay & Offline Translation (`main.py`)

**Default CPU mode (`0 MB VRAM`, recommended while gaming):**
```powershell
# Japanese -> Vietnamese (offline pivot + speaker diarization)
python main.py --lang ja

# English -> Vietnamese (skips ja->en automatically, ~0.12s/line)
python main.py --lang en

# Save to a specific file with known speaker count
python main.py --lang en --num-speakers 2 --output session.txt
```

**GPU mode (faster & more accurate when GPU is free):**
```powershell
python main.py --lang ja --model medium --device cuda --local-device cuda
```

**Optional cloud live engine (BYOK via Windows Credential Manager):**
```powershell
python main.py --lang ja --engine gemini
```

> Stop cleanly via **Right-click `CC` tray icon → Quit** (or `Ctrl+C` in the terminal) so post-hoc speaker clustering runs and updates `[Speaker N]` labels in your output file.

#### `main.py` CLI Reference

| Flag | Default | Description |
|---|---|---|
| `--model` | `small` | Faster-Whisper model size: `tiny`, `base`, `small`, `medium`, `large-v3`. |
| `--device` | `cpu` | Device for Faster-Whisper: `cpu`, `cuda`, or `auto`. Defaults to `cpu` (`0 MB VRAM`). |
| `--local-device` | `cpu` | Device for the offline Pivot translator: `cpu`, `cuda`, or `auto`. |
| `--lang` | `auto` | Lock source language (e.g. `ja`, `en`, `zh`, `ko`) for faster & cleaner STT, or `auto`. |
| `--whisper-translate` | `False` | Use Whisper `task="translate"` to output English directly before `en->vi` translation. |
| `--silence` | `0.45` | Silence duration (seconds) before Silero VAD cuts an utterance. |
| `--max-speech` | `5.0` | Hard maximum utterance duration (seconds) before flushing to STT. |
| `--engine` | `pivot` | Translation backend: `pivot` (JA–EN–VI offline), `local` (NLLB-200), or `gemini` (cloud BYOK). |
| `--ja-en-model` | `staka/fugumt-ja-en` | Stage 1 HF repo for `pivot` mode (`ja -> en`). |
| `--en-vi-model` | `VietAI/envit5-translation` | Stage 2 HF repo for `pivot` mode (`en -> vi`). |
| `--local-model` | `JustFrederik/nllb-200-distilled-600M-ct2-int8` | CTranslate2 repo used with `--engine local`. |
| `--gemini-model` | `gemini-3.5-flash-lite` | Gemini model used with `--engine gemini`. |
| `--clear-ms` | `8000` | Auto-hide overlay text after N ms of silence. |
| `--output` | `translations.txt` | Output file path for bilingual transcripts (pass `""` to disable). |
| `--no-diarize` | `False` | Disable speaker embedding & clustering (`[Speaker N]` labels). |
| `--speaker-threshold` | `0.55` | Cosine similarity threshold for merging speaker clusters. |
| `--num-speakers` | `None` | Force an exact speaker count during post-hoc clustering (e.g. `--num-speakers 2`). |

#### System Tray Controls (`CC` icon)
- **Double-click `CC`:** Quick toggle subtitle overlay on/off.
- **Right-click `CC`:**
  - Toggle subtitles
  - Toggle original source line
  - Configure / update / delete Gemini API key (stored securely in Windows Credential Manager)
  - Clear current overlay text
  - Quit (triggers post-hoc speaker clustering)

---

### 2. Batch Post-Processing & ASR Correction (`polish_transcript.py`)

Polishes any transcript created by `main.py` using Gemini API in large batches without overwriting the original file.

```powershell
# Basic polish (creates gta_polished.txt)
python polish_transcript.py gta.txt

# With context note and speaker renaming
python polish_transcript.py gta.txt --context "GTA V cutscene, Michael and Trevor arguing" --rename "Speaker 1=Michael" "Speaker 2=Trevor"

# Fix obvious ASR errors in the source line as well (--fix-source)
python polish_transcript.py jojo.txt --fix-source --context "JoJo Part 4: Kira Yoshikage monologue" --rename "Speaker 1=Kira" "Speaker 2=Shigechi"

# Custom output path and batch size
python polish_transcript.py session.txt --batch-size 50 --output session_final.txt
```

#### `polish_transcript.py` CLI Reference

| Argument / Flag | Default | Description |
|---|---|---|
| `input` | *(required)* | Input transcript file generated by `main.py`. |
| `-o`, `--output` | `<stem>_polished<ext>` | Output file path (original file is never overwritten). |
| `--model` | `gemini-3.5-flash-lite` | Gemini model used for post-processing. |
| `--context` | `""` | Scene/domain note to improve tone, terminology, and pronoun consistency. |
| `--rename` | `None` | One or more `"Speaker N=Name"` mappings (e.g. `"Speaker 1=Michael" "Speaker 2=Trevor"`). |
| `--fix-source` | `False` | Also let Gemini correct obvious ASR homophone/proper-noun errors in the source line. |
| `--batch-size` | `40` | Number of dialogue lines sent per Gemini API request. |
| `--timeout-ms` | `60000` | Per-request HTTP timeout in milliseconds. |

---

## Project Structure

```text
live-subtitle/
├── audio_listener.py      # WASAPI Loopback + Silero VAD (ONNX)
├── stt_engine.py          # Faster-Whisper STT, CUDA preflight, loop cleaner, word timestamps
├── diarizer.py            # WeSpeaker ResNet34-LM ONNX + online/post-hoc cosine clustering
├── pivot_translator.py    # Default offline JA->EN->VI / EN->VI CT2 INT8 + LRU cache
├── local_translator.py    # Optional offline NLLB-200 600M INT8 translator
├── translator.py          # Optional Gemini BYOK streaming translator (keyring)
├── overlay_ui.py          # PyQt6 click-through overlay, tray icon, API key dialog
├── main.py                # Multi-threaded live pipeline & session finalizer
├── polish_transcript.py   # Batch Gemini post-processor & ASR proofreader
├── examples/              # Curated before/after sample transcripts
├── models/                # Local CT2 INT8 & ONNX weights (gitignored)
├── PROJECT_SPEC.md        # Detailed architecture specification
└── requirements.txt       # Python dependencies
```

---

## Troubleshooting

- **Missing `cublas64_12.dll` when using `--device cuda`:** Install `pip install nvidia-cublas-cu12 nvidia-cudnn-cu12` inside `.venv`, or run on CPU (`--device cpu --local-device cpu`).
- **Gemini API key errors:** Configure or update your key from **Right-click `CC` → Cài đặt Gemini API Key...** (stored in Windows Credential Manager via `keyring`).
- **No audio captured:** Confirm your Windows default playback device is active and unmuted. Technical logs and per-line latencies are recorded in `live_subtitle.log`.
