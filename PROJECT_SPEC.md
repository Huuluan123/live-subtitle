# AI Live Subtitle & Bilingual Transcript Assistant (Windows)

## 1. Goal & Product Positioning
A Windows desktop application designed as a **2-stage Human-in-the-Loop subtitle and transcript pipeline** for games, media, and conversations without existing subtitles:

1. **Stage 1 — Local Real-Time Capture & Draft Translation (`main.py`):**
   Captures system audio via Windows WASAPI Loopback, segments speech with Silero VAD (ONNX), transcribes locally with Faster-Whisper (with word-level timestamps), drafts Vietnamese translations offline via a compact **Hub-and-Spoke Pivot** pipeline (`CTranslate2 INT8`), displays a transparent click-through PyQt6 overlay, and performs **post-hoc agglomerative speaker diarization** (`WeSpeaker ResNet34-LM ONNX`) on shutdown. Defaults to **`0 MB VRAM` (CPU)** so it never contends with games.
2. **Stage 2 — Context-Aware Post-Processing (`polish_transcript.py`):**
   Sends the full recorded transcript in batches (default `40` lines/request) to the Gemini API (BYOK via Windows Credential Manager) to fix obvious ASR errors (`--fix-source`), rename speaker labels (`--rename`), preserve consistent pronouns, and produce natural Vietnamese dialogue.

## 2. Pipeline Architecture
```text
System Audio (WASAPI Loopback, non-blocking callback)
        │
        ▼
Silero VAD (ONNX, 16 kHz mono float32)
        │  silence=0.45s | soft cut=3.0s | hard cap=5.0s
        ▼
Faster-Whisper (CTranslate2, default: small / cpu / int8, 8 threads)
        │  word_timestamps=True -> sentence spans + repetition cleaner
        ▼
WeSpeaker ResNet34-LM (ONNX, 256-dim embeddings, CPU)
        │  online labels during playback + global agglomerative clustering on exit
        ▼
Translation Engine (--engine pivot | local | gemini)
  ├── pivot (default): FuguMT (ja->en, 61.8 MB) -> EnViT5 (en->vi, 265.7 MB) + LRU cache
  ├── local (optional): NLLB-200 distilled 600M INT8 (200 languages, English pivot)
  └── gemini (optional BYOK): google-genai streaming API (gemini-3.5-flash-lite)
        │
        ├── PyQt6 Transparent Click-Through Overlay + System Tray ("CC")
        └── Bilingual Transcript Output (--output translations.txt)
                    │
                    ▼  (optional Stage 2)
        polish_transcript.py (Gemini batch API, --context, --rename, --fix-source)
                    │
                    ▼
        <name>_polished.txt  (original file never overwritten)
```

## 3. Module Responsibilities

| File | Responsibility |
|---|---|
| `audio_listener.py` | Captures Windows default WASAPI loopback via `PyAudioWPatch` using a **non-blocking `stream_callback`**, resamples to 16 kHz mono `float32`, segments speech with **Silero VAD (`onnx=True`)** (`torch 2.16+` compatible), pre-buffers 160 ms, and pushes bounded chunks into a `queue.Queue`. |
| `stt_engine.py` | Wraps `faster-whisper` (`CTranslate2`) with automatic `cpu_threads = min(8, os.cpu_count())`, `beam_size=1`, `temperature=0.0`, CUDA runtime DLL registration/preflight (`cublas64_12.dll`), automatic CUDA-to-CPU fallback, `word_timestamps`-based sentence splitting, and `_clean_hallucinations()` (trims trailing character & phrase loops while preserving valid speech). |
| `diarizer.py` | Lightweight on-device speaker diarization using **WeSpeaker ResNet34-LM ONNX (`25.3 MB`)** via `onnxruntime` + `torchaudio.compliance.kaldi.fbank` (CMN-normalized 80-bin features). Extracts 256-dim voiceprints once per sentence, tracks provisional online labels during playback, and runs **global agglomerative cosine clustering (`cluster_session`)** on shutdown using clear core utterances (`>= 1.2s`). |
| `pivot_translator.py` | Default **Hub-and-Spoke** offline translator (`CTranslate2 INT8`): Stage 1 `staka/fugumt-ja-en` (`61.8 MB`), Stage 2 `VietAI/envit5-translation` (`265.7 MB`, with safe `spiece.model` conversion shim). Includes an in-memory **LRU cache (512 entries)** for repeated lines, strips stray subtitle HTML tags (`<i>`, `</i>`), skips `ja->en` automatically for English inputs/lyrics, and batches multi-sentence inputs so clauses are never dropped. |
| `local_translator.py` | Optional multilingual fallback using `JustFrederik/nllb-200-distilled-600M-ct2-int8` (`CTranslate2` + `tokenizers`, 200 languages) with automatic English pivot (`src -> eng_Latn -> vie_Latn`, `beam_size=4`). |
| `translator.py` | Optional BYOK Gemini translator using `keyring` (Windows Credential Manager) and `google-genai` (`gemini-3.5-flash-lite` default). Streaming output, AFC disabled, `timeout=20000ms`, structured error classification (`401/403`, `404`, `429`, `504`, network), and `system_instruction` fallback. |
| `overlay_ui.py` | PyQt6 frameless, always-on-top, translucent, click-through overlay (`FramelessWindowHint`, `WindowStaysOnTopHint`, `WA_TranslucentBackground`, `WindowTransparentForInput`, `WA_TransparentForMouseEvents`, `WA_ShowWithoutActivating`), System Tray controller (`CC`), and BYOK API key dialog. |
| `main.py` | Multi-threaded pipeline controller (`AudioListenerThread` -> `STTWorkerThread` -> `TranslationWorkerThread` / `ThreadPoolExecutor`), delivering thread-safe UI updates via `pyqtSignal` (`Qt.ConnectionType.QueuedConnection`) with monotonic `seq_id` guards, live transcript appending, post-hoc speaker relabeling on shutdown, and technical latency logging to `live_subtitle.log`. |
| `polish_transcript.py` | Standalone CLI batch post-processor for transcripts generated by `main.py`. Parses both `[ts] [Speaker N] [lang] text` and `[ts] [lang] text`, sends batches (default 40 lines/request) to Gemini with `--context`, `--rename`, and optional `--fix-source` (LLM-based ASR post-correction), writing `<stem>_polished.txt`. |

## 4. Technical Constraints & Design Principles
- **Target OS:** Windows 11 (Python 3.11+ inside `.venv`).
- **Gaming-Safe Default (`0 MB VRAM`):** Both Whisper and translation default to CPU `INT8` so 3D games on limited-VRAM GPUs (e.g. RTX 4050 Laptop 45W / 6GB VRAM) suffer no contention. CUDA is opt-in via `--device cuda --local-device cuda` (with `nvidia-cublas-cu12` and `nvidia-cudnn-cu12`).
- **Security & Repo Hygiene:** API keys are never hardcoded (stored in Windows Credential Manager via `keyring`). Local model weights (`models/`), logs (`*.log`), and scratch transcripts (`*.txt` except `requirements.txt` and `examples/*.txt`) are excluded in `.gitignore`.
- **Resilience:** Explicit exception handling and graceful fallbacks for missing loopback devices, missing CUDA runtime DLLs, network dropouts, invalid/missing API keys, and rate limits/timeouts.
- **Practical Scope:** Rather than attempting to beat cloud live-translate systems under heavy BGM/SFX, this project optimizes for **fast, zero-VRAM offline drafting + high-quality batch localization**.
