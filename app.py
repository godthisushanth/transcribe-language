"""
Transcribe Language — a free, self-hosted Gradio app for transcribing and
translating audio/video using local Whisper models.

No API keys, no cloud calls — everything runs locally on your machine. Two
backends are supported:
  - faster-whisper (CTranslate2): CPU everywhere (Linux/HF Spaces/Mac/Windows).
  - mlx-whisper: Apple Silicon GPU acceleration, auto-used when available —
    CTranslate2 has no Metal/ANE support, so on an Apple Silicon Mac this is
    roughly an order of magnitude faster for the same model and accuracy.

Strong support for Telugu and other Indian languages (Hindi, Tamil, Kannada,
Malayalam, Marathi, Bengali, Gujarati, Punjabi, Urdu), plus auto-detect and
an optional "translate to English" mode.
"""

import os
import platform
import shutil
import subprocess
import tempfile
import wave
from types import SimpleNamespace

import gradio as gr
from faster_whisper import WhisperModel
from yt_dlp import YoutubeDL

# Apple Silicon Macs get a GPU-accelerated backend via MLX (CTranslate2 only
# supports CPU/CUDA, not Apple's GPU/ANE). Everywhere else falls back to
# faster-whisper on CPU. Detected once at import time.
try:
    if platform.system() == "Darwin" and platform.machine() in ("arm64", "aarch64"):
        import mlx_whisper
        HAS_MLX = True
    else:
        HAS_MLX = False
except ImportError:
    HAS_MLX = False

# faster-whisper model name -> mlx-community Hugging Face repo.
MLX_MODEL_REPOS = {
    "tiny": "mlx-community/whisper-tiny-mlx",
    "base": "mlx-community/whisper-base-mlx",
    "small": "mlx-community/whisper-small-mlx",
    "medium": "mlx-community/whisper-medium-mlx",
    "large-v2": "mlx-community/whisper-large-v2-mlx",
    "large-v3": "mlx-community/whisper-large-v3-mlx",
    "distil-large-v3": "mlx-community/distil-whisper-large-v3",
}

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------

MODEL_SIZES = [
    "tiny",
    "base",
    "small",
    "medium",
    "large-v2",
    "large-v3",
    "distil-large-v3",
]
DEFAULT_MODEL_SIZE = "large-v3"

# Whisper language codes. Indian languages are listed first since this app
# is tuned for them; "Auto-detect" lets Whisper pick the language itself.
LANGUAGES = {
    "Auto-detect": None,
    "Telugu": "te",
    "Hindi": "hi",
    "Tamil": "ta",
    "Kannada": "kn",
    "Malayalam": "ml",
    "Marathi": "mr",
    "Bengali": "bn",
    "Gujarati": "gu",
    "Punjabi": "pa",
    "Urdu": "ur",
    "English": "en",
}

# Cache loaded models so switching model size doesn't reload every request,
# and repeated runs with the same size are instant.
_MODEL_CACHE = {}


def _get_ffmpeg_path():
    path = shutil.which("ffmpeg")
    if path is None:
        raise gr.Error(
            "ffmpeg was not found on this system. Install it (e.g. `brew install "
            "ffmpeg` on macOS, or `apt-get install ffmpeg` on Debian/Ubuntu) and "
            "restart the app."
        )
    return path


def load_model(model_size: str, compute_type: str = "int8") -> WhisperModel:
    """Load (or reuse) a faster-whisper model. Runs on CPU with int8 quantization
    by default, which needs no GPU and works well for Indian language transcription.
    CTranslate2 otherwise defaults to a conservative thread count (~4) regardless
    of how many cores the machine has, so we explicitly use all of them."""
    key = (model_size, compute_type)
    if key not in _MODEL_CACHE:
        _MODEL_CACHE[key] = WhisperModel(
            model_size,
            device="cpu",
            compute_type=compute_type,
            cpu_threads=os.cpu_count() or 4,
        )
    return _MODEL_CACHE[key]


def _wav_duration(wav_path: str) -> float:
    with wave.open(wav_path, "rb") as f:
        return f.getnframes() / float(f.getframerate())


def _collapse_repeated_words(text: str) -> str:
    """Collapse runs of the same word/short-phrase repeated back-to-back — a
    Whisper hallucination pattern where the model runs out of real content
    (esp. on short clips with no trailing silence for it to key off) and
    loops instead of stopping cleanly. decode-time settings like
    hallucination_silence_threshold need an actual silence gap to detect;
    this catches the pattern directly regardless of cause. Single-word loops
    are almost always hallucination (2+ reps trigger collapse); short phrase
    loops need 3+ reps since 2x can be legitimate emphasis in natural speech.
    """
    words = text.split()
    if not words:
        return text
    out = []
    i, n = 0, len(words)
    while i < n:
        matched = False
        for unit_len in (1, 2, 3, 4):
            threshold = 2 if unit_len == 1 else 3
            if i + unit_len * threshold > n:
                continue
            unit = words[i:i + unit_len]
            reps = 1
            j = i + unit_len
            while j + unit_len <= n and words[j:j + unit_len] == unit:
                reps += 1
                j += unit_len
            if reps >= threshold:
                out.extend(unit)  # keep exactly one occurrence
                i = j
                matched = True
                break
        if not matched:
            out.append(words[i])
            i += 1
    return " ".join(out)


def _clean_text(text: str) -> str:
    """Strip stray U+FFFD replacement characters (a known Whisper segment-
    boundary decode artifact in non-Latin scripts) and collapse hallucinated
    word/phrase repetition loops."""
    text = text.replace("�", "").strip()
    return _collapse_repeated_words(text)


def transcribe_with_mlx(audio_path, model_size, lang_code, whisper_task, progress=None):
    """Run transcription via mlx-whisper (Apple Silicon GPU/ANE, through Metal).
    Returns (segments, info) shaped like faster-whisper's so the rest of the
    pipeline (SRT/plain-text building) doesn't need to know which backend ran."""
    repo = MLX_MODEL_REPOS.get(model_size, MLX_MODEL_REPOS["large-v3"])
    if progress:
        progress(0.3, desc="Transcribing (Apple GPU via MLX)…")

    result = mlx_whisper.transcribe(
        audio_path,
        path_or_hf_repo=repo,
        language=lang_code,
        task=whisper_task,
        # Same rationale as the faster-whisper path: avoid compounding
        # low-confidence retries across segments.
        condition_on_previous_text=False,
        # mlx-whisper's decoder is a closer port of the original openai-whisper
        # reference implementation, which has no hard n-gram-repeat blocker
        # (unlike CTranslate2's no_repeat_ngram_size, not exposed here). On
        # unclear/noisy audio it can get stuck repeating a phrase dozens of
        # times. word_timestamps + hallucination_silence_threshold lets it
        # detect and skip those stretches instead of looping — confirmed via
        # direct A/B test to eliminate repetition loops that otherwise occur.
        word_timestamps=True,
        hallucination_silence_threshold=2.0,
    )

    segments = [
        SimpleNamespace(start=seg["start"], end=seg["end"], text=_clean_text(seg["text"]))
        for seg in result["segments"]
        if _clean_text(seg["text"])
    ]
    info = SimpleNamespace(
        language=result.get("language"),
        # mlx-whisper doesn't expose a language-detection confidence score.
        language_probability=None,
        duration=_wav_duration(audio_path),
    )
    if progress:
        progress(0.95, desc="Transcribing (Apple GPU via MLX)…")
    return segments, info


def run_whisper_backend(audio_path, model_size, lang_code, whisper_task, progress=None, beam_size=1, vad_filter=True):
    """Shared dispatch: run transcription via whichever backend is active
    (MLX GPU on Apple Silicon, faster-whisper CPU elsewhere) and return
    (segments, info) in a uniform shape."""
    if HAS_MLX:
        return transcribe_with_mlx(audio_path, model_size, lang_code, whisper_task, progress=progress)

    model = load_model(model_size)
    segments_iter, info = model.transcribe(
        audio_path,
        language=lang_code,
        task=whisper_task,
        beam_size=int(beam_size),
        vad_filter=bool(vad_filter),
        condition_on_previous_text=False,
        no_repeat_ngram_size=3,
    )
    segments = []
    for seg in segments_iter:
        cleaned = _clean_text(seg.text)
        if cleaned:
            segments.append(SimpleNamespace(start=seg.start, end=seg.end, text=cleaned))
        if progress and info.duration:
            frac = min(seg.end / info.duration, 1.0)
            progress(0.3 + 0.65 * frac, desc=f"Transcribing… {seg.end:.0f}s / {info.duration:.0f}s")
    return segments, info


def extract_audio(input_path: str) -> str:
    """Extract/convert the input media to a 16kHz mono WAV file using ffmpeg.
    This works for both audio and video files (ffmpeg pulls the audio track)."""
    ffmpeg = _get_ffmpeg_path()
    out_fd, out_path = tempfile.mkstemp(suffix=".wav")
    os.close(out_fd)

    cmd = [
        ffmpeg,
        "-y",
        "-i", input_path,
        "-vn",  # drop video stream
        "-ac", "1",  # mono
        "-ar", "16000",  # 16kHz, what Whisper expects
        "-acodec", "pcm_s16le",
        out_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        os.remove(out_path)
        raise gr.Error(f"ffmpeg failed to extract audio:\n{result.stderr[-2000:]}")
    return out_path


def download_from_url(url: str, progress=None) -> str:
    """Download the best available audio track from a YouTube (or other
    yt-dlp-supported) URL into a temp dir and return the local file path.
    Uses yt-dlp directly against the source site — no API key, nothing
    routed through a third-party transcription service."""
    ffmpeg = _get_ffmpeg_path()
    out_dir = tempfile.mkdtemp(prefix="ytaudio_")

    def hook(d):
        if progress is None:
            return
        if d.get("status") == "downloading":
            pct_str = d.get("_percent_str", "0%").strip().replace("%", "")
            try:
                pct = float(pct_str) / 100.0
            except ValueError:
                pct = 0.0
            progress(min(0.1, 0.02 + 0.08 * pct), desc="Downloading audio from URL…")

    base_opts = {
        "format": "bestaudio/best",
        "outtmpl": os.path.join(out_dir, "%(id)s.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "ffmpeg_location": ffmpeg,
        "progress_hooks": [hook] if progress else [],
    }

    # YouTube periodically throttles/blocks the default web player client with
    # 403s. Falling back through a couple of alternate player clients is the
    # standard yt-dlp workaround and needs no auth/API key.
    player_client_fallbacks = [None, "android", "ios", "tv"]

    last_error = None
    for client in player_client_fallbacks:
        ydl_opts = dict(base_opts)
        if client:
            ydl_opts["extractor_args"] = {"youtube": {"player_client": [client]}}
        try:
            with YoutubeDL(ydl_opts) as ydl:
                info = ydl.extract_info(url, download=True)
                downloaded_path = ydl.prepare_filename(info)
            if os.path.exists(downloaded_path):
                return downloaded_path
            last_error = "Download finished but the expected audio file was not found."
        except Exception as e:  # yt-dlp raises its own DownloadError subclasses
            last_error = str(e)
            continue

    shutil.rmtree(out_dir, ignore_errors=True)
    raise gr.Error(f"Couldn't download audio from that URL:\n{last_error}")


def format_timestamp(seconds: float, always_include_hours: bool = True, decimal_marker: str = ",") -> str:
    """Format seconds as HH:MM:SS,mmm (SRT-style)."""
    milliseconds = round(seconds * 1000.0)

    hours = milliseconds // 3_600_000
    milliseconds -= hours * 3_600_000

    minutes = milliseconds // 60_000
    milliseconds -= minutes * 60_000

    secs = milliseconds // 1_000
    milliseconds -= secs * 1_000

    hours_marker = f"{hours:02d}:" if always_include_hours or hours > 0 else ""
    return f"{hours_marker}{minutes:02d}:{secs:02d}{decimal_marker}{milliseconds:03d}"


def build_srt(segments) -> str:
    lines = []
    for i, seg in enumerate(segments, start=1):
        start = format_timestamp(seg.start)
        end = format_timestamp(seg.end)
        lines.append(str(i))
        lines.append(f"{start} --> {end}")
        lines.append(seg.text.strip())
        lines.append("")
    return "\n".join(lines)


def build_readable_transcript(segments) -> str:
    lines = []
    for seg in segments:
        start = format_timestamp(seg.start, decimal_marker=".")
        end = format_timestamp(seg.end, decimal_marker=".")
        lines.append(f"[{start} --> {end}] {seg.text.strip()}")
    return "\n".join(lines)


def transcribe(
    media_file,
    url,
    model_size,
    language_choice,
    task,
    vad_filter,
    beam_size,
    progress=gr.Progress(),
):
    url = (url or "").strip()
    if not url and media_file is None:
        raise gr.Error("Upload an audio/video file, or paste a YouTube/video URL.")

    downloaded_dir = None
    temp_audio_path = None
    try:
        if url:
            progress(0, desc="Downloading audio from URL…")
            input_path = download_from_url(url, progress=progress)
            downloaded_dir = os.path.dirname(input_path)
        else:
            input_path = media_file if isinstance(media_file, str) else media_file.name
            progress(0, desc="Preparing audio…")

        # Normalize whatever we got (upload or download, any container/codec)
        # to 16k mono WAV for the model.
        temp_audio_path = extract_audio(input_path)
        audio_path = temp_audio_path

        lang_code = LANGUAGES.get(language_choice)
        whisper_task = "translate" if task == "Translate to English" else "transcribe"

        backend_desc = "Apple GPU via MLX" if HAS_MLX else "CPU"
        progress(0.15, desc=f"Loading '{model_size}' model ({backend_desc}, first run downloads it)…")
        progress(0.3, desc="Transcribing…")
        segments, info = run_whisper_backend(
            audio_path, model_size, lang_code, whisper_task,
            progress=progress, beam_size=beam_size, vad_filter=vad_filter,
        )
        if not segments:
            raise gr.Error("No speech was detected in this file.")

        timestamped = build_readable_transcript(segments)
        plain_text = " ".join(seg.text.strip() for seg in segments).strip()
        srt_content = build_srt(segments)

        detected_lang_name = next(
            (name for name, code in LANGUAGES.items() if code == info.language), info.language
        )
        confidence_clause = (
            f", confidence {info.language_probability:.0%}" if info.language_probability is not None else ""
        )
        backend_clause = " · Apple GPU (MLX)" if HAS_MLX else ""
        detected_info = (
            f"Detected language: **{detected_lang_name}** "
            f"({info.language}){confidence_clause} · "
            f"audio duration {info.duration:.1f}s{backend_clause}"
        )

        # Write downloadable files
        out_dir = tempfile.mkdtemp()
        txt_path = os.path.join(out_dir, "transcript.txt")
        srt_path = os.path.join(out_dir, "transcript.srt")
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(plain_text)
        with open(srt_path, "w", encoding="utf-8") as f:
            f.write(srt_content)

        progress(1.0, desc="Done")
        return timestamped, plain_text, detected_info, txt_path, srt_path

    finally:
        if temp_audio_path and os.path.exists(temp_audio_path):
            os.remove(temp_audio_path)
        if downloaded_dir and os.path.exists(downloaded_dir):
            shutil.rmtree(downloaded_dir, ignore_errors=True)


# --------------------------------------------------------------------------
# UI
# --------------------------------------------------------------------------

THEME = gr.themes.Soft(
    primary_hue="orange",
    secondary_hue="blue",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
)

CUSTOM_CSS = """
.twl-hero { text-align: center; padding: 6px 0 2px 0; }
.twl-hero h1 {
    font-size: 2.1rem; margin: 0 0 6px 0; font-weight: 800;
    background: linear-gradient(90deg, #f97316, #fb923c 55%, #f59e0b);
    -webkit-background-clip: text; background-clip: text; color: transparent;
}
.twl-hero p { opacity: 0.85; font-size: 0.95rem; margin: 3px 0; }
.twl-badge {
    display: inline-block; margin-top: 8px; padding: 5px 16px; border-radius: 999px;
    font-size: 0.85rem; font-weight: 600;
    background: rgba(249, 115, 22, 0.14); border: 1px solid rgba(249, 115, 22, 0.35);
}

#twl-input-card, #twl-result-card { border-radius: 18px !important; }

/* Gradio's Soft theme fills component label text (field labels, info-tooltip
   labels, floating file-upload labels) with a solid primary-color background
   — a theme quirk, worse with a bold accent hue like orange. Reset to plain
   labels; keep the accent only on interactive controls (buttons, selected
   tabs/radios), not on static field labels. */
span.has-info, span.svelte-g2oxp3, label.float {
    background: transparent !important; color: inherit !important;
}

/* Mobile step pager — a segmented control that "slides" between the Input
   and Result panels instead of a long vertical scroll. Hidden on desktop,
   where both panels already sit side by side. */
.twl-step-toggle { display: none; gap: 6px; justify-content: center; margin: 2px 0 16px 0; }
.twl-step-toggle button { border-radius: 999px !important; font-weight: 600 !important; }
.twl-step-toggle button.twl-selected {
    background: linear-gradient(90deg, #f97316, #f59e0b) !important;
    color: white !important; border-color: transparent !important;
}

@media (max-width: 768px) {
    .twl-step-toggle { display: flex !important; }
    #twl-slider-viewport { overflow: hidden; }
    #twl-slider-track {
        display: flex !important; flex-wrap: nowrap !important; width: 200% !important;
        transition: transform 0.35s ease;
    }
    #twl-slider-track.twl-show-result { transform: translateX(-50%) !important; }
    #twl-input-card, #twl-result-card {
        width: 50% !important; min-width: 50% !important; flex: none !important;
    }
}
"""

_SHOW_INPUT_JS = """
() => {
    document.getElementById('twl-slider-track')?.classList.remove('twl-show-result');
    document.getElementById('twl-step-input-btn')?.classList.add('twl-selected');
    document.getElementById('twl-step-result-btn')?.classList.remove('twl-selected');
}
"""
_SHOW_RESULT_JS = """
() => {
    document.getElementById('twl-slider-track')?.classList.add('twl-show-result');
    document.getElementById('twl-step-result-btn')?.classList.add('twl-selected');
    document.getElementById('twl-step-input-btn')?.classList.remove('twl-selected');
}
"""

with gr.Blocks(title="Transcribe Language", theme=THEME, css=CUSTOM_CSS) as demo:
    gr.HTML(
        f"""
        <div class="twl-hero">
          <h1>🎙️ Transcribe Language</h1>
          <p>Free, self-hosted transcription &amp; translation for audio/video — no API keys, no cloud calls.</p>
          <p>Tuned for <b>Telugu</b>, Hindi, Tamil, Kannada, Malayalam, Marathi, Bengali, Gujarati, Punjabi, Urdu — plus auto-detect and any language Whisper supports.</p>
          <span class="twl-badge">{"⚡ Apple GPU (MLX) accelerated" if HAS_MLX else "🖥️ Running on CPU (faster-whisper)"}</span>
        </div>
        """
    )

    with gr.Row(elem_classes=["twl-step-toggle"]):
        step_input_btn = gr.Button("① Input", elem_id="twl-step-input-btn", elem_classes=["twl-selected"], size="sm")
        step_result_btn = gr.Button("② Result", elem_id="twl-step-result-btn", size="sm")

    with gr.Column(elem_id="twl-slider-viewport"):
        with gr.Row(elem_id="twl-slider-track"):
            with gr.Column(scale=1, elem_id="twl-input-card"):
                with gr.Group():
                    with gr.Tab("Upload file"):
                        media_input = gr.File(
                            label="Audio or video file",
                            file_types=["audio", "video"],
                        )
                    with gr.Tab("From URL"):
                        url_input = gr.Textbox(
                            label="YouTube / video URL",
                            placeholder="https://www.youtube.com/watch?v=...",
                            info="Downloads just the audio track locally via yt-dlp, then transcribes it — only use URLs you have the rights to transcribe.",
                        )
                    language_choice = gr.Dropdown(
                        choices=list(LANGUAGES.keys()),
                        value="Auto-detect",
                        label="Spoken language",
                        info="Pick the language if known — it improves accuracy over auto-detect.",
                    )
                    task = gr.Radio(
                        choices=["Transcribe", "Translate to English"],
                        value="Transcribe",
                        label="Task",
                        info="'Translate to English' outputs an English transcript regardless of the source language.",
                    )
                    with gr.Accordion("Advanced options", open=False):
                        model_size = gr.Dropdown(
                            choices=MODEL_SIZES,
                            value=DEFAULT_MODEL_SIZE,
                            label="Model size",
                            info="Defaults to 'large-v3' — smaller Indic languages like Telugu need it for correct script; 'medium'/'small' are faster but can mis-render the script.",
                        )
                        beam_size = gr.Slider(
                            1, 10, value=1, step=1, label="Beam size",
                            info=(
                                "CPU backend only (ignored on Apple GPU/MLX). 1 = fastest (greedy); "
                                "higher is slightly more accurate but multiplies compute time roughly linearly."
                                if HAS_MLX else
                                "1 = fastest (greedy). Higher is slightly more accurate but multiplies compute time roughly linearly — expensive combined with large-v3."
                            ),
                        )
                        vad_filter = gr.Checkbox(
                            value=True,
                            label="Voice activity detection (skip silence)",
                            info="CPU backend only (ignored on Apple GPU/MLX)." if HAS_MLX else None,
                        )
                    run_btn = gr.Button("✨ Transcribe", variant="primary", size="lg")

            with gr.Column(scale=2, elem_id="twl-result-card"):
                with gr.Group():
                    detected_info = gr.Markdown()
                    with gr.Tab("Timestamped transcript"):
                        timestamped_output = gr.Textbox(
                            label="Timestamped transcript", lines=18, show_copy_button=True
                        )
                        srt_file = gr.File(label="Download .srt")
                    with gr.Tab("Plain text"):
                        plain_output = gr.Textbox(
                            label="Plain text", lines=18, show_copy_button=True
                        )
                        txt_file = gr.File(label="Download .txt")

    run_event = run_btn.click(
        fn=transcribe,
        inputs=[media_input, url_input, model_size, language_choice, task, vad_filter, beam_size],
        outputs=[timestamped_output, plain_output, detected_info, txt_file, srt_file],
    )
    # On mobile, auto-advance to the Result panel once transcription finishes
    # so the user isn't left staring at the Input panel wondering what happened.
    run_event.then(fn=None, js=_SHOW_RESULT_JS)

    step_input_btn.click(fn=None, js=_SHOW_INPUT_JS)
    step_result_btn.click(fn=None, js=_SHOW_RESULT_JS)

if __name__ == "__main__":
    demo.queue().launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.environ.get("PORT", 7860)),
    )
