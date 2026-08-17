# Transcribe Language

A free, fully self-hosted [Gradio](https://gradio.app) app that transcribes
and translates audio/video files using local Whisper models — [faster-whisper](https://github.com/SYSTRAN/faster-whisper)
(CTranslate2) everywhere, with automatic GPU acceleration via [MLX](https://github.com/ml-explore/mlx)
on Apple Silicon Macs.

- **No API keys required.** No calls to OpenAI, Google, or any other cloud
  service — everything runs locally on your CPU (or GPU, if available).
- **Tuned for Indian languages**: Telugu, Hindi, Tamil, Kannada, Malayalam,
  Marathi, Bengali, Gujarati, Punjabi, Urdu — plus auto-detect and any other
  language Whisper supports.
- **Translate to English** mode, in addition to same-language transcription.
- Accepts both audio and video files — video is demuxed to audio with `ffmpeg`.
- **Also accepts a YouTube (or other [yt-dlp](https://github.com/yt-dlp/yt-dlp)-supported)
  URL** — paste a link in the "From URL" tab and it downloads just the audio
  track directly from the source site (no third-party transcription API
  involved), then transcribes it locally.
- Outputs a **timestamped transcript** (with downloadable `.srt`) and a
  **plain text** transcript (with downloadable `.txt`).

## How it works

1. If you gave a URL, `yt-dlp` downloads just the audio track from the
   source site directly to a temp folder (no upload, no third-party API).
   Otherwise, your uploaded file is used directly.
2. That file is passed through `ffmpeg` to extract a 16kHz mono WAV audio
   track (this also handles video files/containers of any codec).
3. The audio is transcribed (or translated) locally by a Whisper model. On
   an **Apple Silicon Mac**, the app auto-detects `mlx-whisper` and runs on
   the GPU via Metal — CTranslate2 (what `faster-whisper` uses) has no
   Metal/ANE support, so this is the difference between a 3-minute clip
   taking ~90 seconds vs. ~13 minutes. Everywhere else it falls back to
   `faster-whisper` on CPU. The UI shows which backend is active.
4. The app renders both a timestamped transcript and a plain-text version,
   and lets you download `.srt` / `.txt` files. Downloaded/temp audio is
   deleted after each run.

> **Note on URLs:** only paste links to content you have the right to
> download and transcribe. The URL feature needs internet access to reach
> the source site (e.g. YouTube) — everything else in this app stays fully
> local/offline.

## Requirements

- Python 3.9+ (3.11–3.13 recommended for widest prebuilt-wheel support)
- `ffmpeg` installed and on your `PATH`
- ~1–3 GB of disk space per Whisper model (downloaded automatically on
  first use and cached under `~/.cache/huggingface`)

### Hardware guidance (latency expectations)

Whisper's decoder generates one token at a time — that step is inherently
sequential, so more CPU cores help only modestly (diminishing returns past
a few cores) and don't fix the fundamental cost of a large model on CPU.
Real speed requires actual hardware acceleration:

| Setup | Backend used | Roughly how fast (`large-v3`) |
|---|---|---|
| **Apple Silicon Mac** (M1–M5) | `mlx-whisper`, auto-detected, uses the GPU via Metal | ~2.5x **faster** than realtime — a 3-minute clip finishes in well under 2 minutes |
| **NVIDIA GPU (CUDA)** | `faster-whisper` on CUDA | Typically 10-20x+ realtime — fastest option overall, not implemented in this app yet (CPU/MLX only) but CTranslate2 supports it if you want to extend `load_model()` |
| **CPU only** (Linux/Intel Mac/Windows/free HF Spaces) | `faster-whisper` on CPU, int8 | ~4-5x **slower** than realtime — a 3-minute clip takes 12-15 minutes on `large-v3` |

If you're CPU-only and that's too slow, drop to `medium` or `small` in
Advanced options (faster, but see the script-accuracy note below) rather
than expecting threading or beam-size tweaks to fix it — they don't touch
the sequential-decode bottleneck.

RAM: `large-v3` needs ~3-4 GB free during inference; `medium` needs
~1.5-2 GB. Not usually the limiting factor next to raw compute.

## Local setup (macOS)

```bash
# 1. Install ffmpeg (skip if already installed)
brew install ffmpeg

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 3. Install Python dependencies
pip install -r requirements.txt

# 4. Run the app
python app.py
```

Then open the URL printed in your terminal (usually
[http://127.0.0.1:7860](http://127.0.0.1:7860)) in your browser.

### Local setup (Linux)

```bash
sudo apt-get update && sudo apt-get install -y ffmpeg
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

## Choosing a model

The "Advanced options" panel lets you pick the Whisper model size:

| Model             | Speed     | Accuracy | Notes                                   |
|-------------------|-----------|----------|------------------------------------------|
| `tiny` / `base`   | Fastest   | Lowest   | Quick tests, English-heavy content       |
| `small`           | Fast      | Good     | Reasonable balance                       |
| `medium`          | Moderate  | Better   | Faster than large, but can misrender Indic scripts |
| `large-v2` / `large-v3` (default) | Slow | Best | Needed for correct script on Telugu & other Indic languages, needs more RAM/CPU |
| `distil-large-v3` | Faster    | Near-large | Distilled model, good speed/accuracy tradeoff |

**Why `large-v3` is the default:** in testing, `medium` correctly detected
Telugu speech but wrote the transcript out in Devanagari (Hindi-style)
script instead of native Telugu script — right language, wrong letters.
`large-v3` produced the correct Telugu script for the same audio. Since
script correctness is the whole point of this app, accuracy wins over speed
by default; drop down to `medium`/`small` in Advanced options if you want
faster turnaround and can tolerate/fix that. On Apple Silicon (MLX backend),
`large-v3` is fast enough that this trade-off barely matters in practice.

The **Beam size** and **Voice activity detection** advanced options only
apply to the CPU (`faster-whisper`) backend — the MLX backend doesn't use
them, since it's fast enough by default that they're not needed.

The model runs on CPU by default with `int8` quantization, so it works
without a GPU. Models are downloaded once from Hugging Face on first use and
cached locally — after that, everything runs offline.

## Free deployment: Hugging Face Spaces

Hugging Face Spaces offers a free tier (CPU) that works well with this app.

1. Create a free account at [huggingface.co](https://huggingface.co) if you
   don't have one.
2. Click **New Space** → give it a name → choose the **Docker** SDK →
   choose the **free CPU** hardware tier → create the Space.
3. Push this project's files (`app.py`, `requirements.txt`, `Dockerfile`,
   `README.md`) to the Space's git repo:

   ```bash
   git init
   git remote add origin https://huggingface.co/spaces/<your-username>/<space-name>
   git add app.py requirements.txt Dockerfile README.md .gitignore
   git commit -m "Initial commit"
   git push origin main
   ```

4. The Space will build the Docker image (installing `ffmpeg` and the
   Python dependencies) and start the app automatically, listening on port
   `7860` as configured in the `Dockerfile`.
5. Once the build finishes, your app will be live at
   `https://huggingface.co/spaces/<your-username>/<space-name>` — free, and
   with no API keys needed.

> **Note:** free CPU Spaces are relatively slow and have limited RAM, and
> always use the `faster-whisper` CPU backend (the MLX/Apple-GPU backend
> only applies when you're running this locally on an Apple Silicon Mac —
> Spaces run Linux containers). For Indian-language transcription on the
> free tier, `small` or `medium` models are a good balance; `large-v3` may
> be slow or hit memory limits on free hardware. You can upgrade to a paid
> CPU/GPU tier for faster large-model inference if needed — this app itself
> never requires it.

## Notes

- The first transcription with a given model size will be slower because
  the model is being downloaded; subsequent runs reuse the cached model.
- All processing (audio extraction + transcription) happens locally/in your
  own container — no audio or text ever leaves your machine or your Space.
