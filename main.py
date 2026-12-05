r"""
MediaVault Backend - FastAPI Server
====================================
Copy this file to: C:\Users\nguon\mediavault-backend\main.py
Then run: python -m uvicorn main:app --reload --port 8000

Requirements (already installed):
  fastapi, uvicorn, yt-dlp, python-multipart, deep-translator, requests, edge-tts
"""

import os
import time
import uuid
import asyncio
import subprocess
import threading
from datetime import timedelta
from pathlib import Path
from typing import Optional, Dict, Any

from fastapi import FastAPI, HTTPException, BackgroundTasks, UploadFile, File, Form
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

import translate_pipeline as tp

# ── App setup ──────────────────────────────────────────────────────────────────
app = FastAPI(title="MediaVault API", version="1.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:4028",
        "https://mediavault4594.builtwithrocket.new",
        "https://mediavault-ready.vercel.app",
    ],
    # Vercel preview deployments of this project (browser uploads go straight to this server)
    allow_origin_regex=r"https://mediavault-ready[\w-]*\.vercel\.app",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── In-memory job store ────────────────────────────────────────────────────────
jobs: Dict[str, Dict[str, Any]] = {}

# ── Download directory ─────────────────────────────────────────────────────────
DOWNLOAD_DIR = Path(os.path.expanduser("~")) / "mediavault-downloads"
DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)

# ── YouTube cookies (fixes "Sign in to confirm you're not a bot") ──────────────
COOKIES_FILE = str(Path(os.path.expanduser("~")) / "mediavault-cookies.txt")

_env_cookies = os.environ.get("YOUTUBE_COOKIES", "").strip()
if _env_cookies:
    Path(COOKIES_FILE).write_text(_env_cookies, encoding="utf-8")

# ── PO Token provider ───────────────────────────────────────────────────────
POT_PROVIDER_URL = os.environ.get("POT_PROVIDER_URL", "").strip()


def merge_pot_provider(extractor_args: Optional[dict]) -> Optional[dict]:
    if not POT_PROVIDER_URL:
        return extractor_args
    merged = dict(extractor_args) if extractor_args else {}
    merged["youtubepot-bgutilhttp"] = {"base_url": [POT_PROVIDER_URL]}
    return merged


def with_cookies(opts: dict) -> dict:
    """Attach cookiefile for YouTube bot-check bypass."""
    if Path(COOKIES_FILE).exists() and Path(COOKIES_FILE).stat().st_size > 0:
        opts["cookiefile"] = COOKIES_FILE
    return opts


class CookiesUpdateRequest(BaseModel):
    cookies: str


@app.post("/settings/cookies")
async def update_cookies(req: CookiesUpdateRequest):
    content = req.cookies.strip()
    if not content:
        raise HTTPException(status_code=400, detail="cookies must not be empty")
    Path(COOKIES_FILE).write_text(content, encoding="utf-8")
    return {"status": "ok", "message": "Cookies updated", "bytes": len(content)}


@app.get("/settings/cookies-status")
async def cookies_status():
    p = Path(COOKIES_FILE)
    if not p.exists() or p.stat().st_size == 0:
        return {"configured": False}
    return {
        "configured": True,
        "updated_at": p.stat().st_mtime,
        "size_bytes": p.stat().st_size,
    }


# ── Request / Response models ──────────────────────────────────────────────────
class MediaInfoRequest(BaseModel):
    url: str


class SaveRequest(BaseModel):
    url: str
    format_id: Optional[str] = "bestvideo+bestaudio/best"
    output_name: Optional[str] = None
    audio_only: Optional[bool] = False


class TrimRequest(BaseModel):
    file_path: str
    start_time: str
    end_time: str
    output_name: Optional[str] = None


class TranslateSubtitleRequest(BaseModel):
    text: str
    source_lang: Optional[str] = "auto"
    target_lang: str = "en"


class DubAudioRequest(BaseModel):
    video_path: str
    audio_path: str
    output_name: Optional[str] = None


class TranslateVideoRequest(BaseModel):
    url: str
    mode: str = "subtitle"          # "subtitle" or "dub"
    target_lang: Optional[str] = "km"
    subtitle_output: Optional[str] = "burn"       # "burn" or "srt" — only used for mode="subtitle"
    voice: Optional[str] = None                   # exact edge-tts voice (optional)
    gender: Optional[str] = None                  # "female" | "male" (used for mode="dub")
    with_subtitles: Optional[bool] = True         # mode="dub": also burn subtitles into the video


# ── Helpers ────────────────────────────────────────────────────────────────────
def format_duration(seconds: float) -> str:
    if not seconds:
        return "0:00"
    seconds = int(seconds)
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    if h:
        return f"{h}:{m:02d}:{s:02d}"
    return f"{m}:{s:02d}"


def _download_with_fallback(url: str, ydl_opts: dict):
    """Shared multi-attempt yt-dlp download used by /save and /translate-video."""
    import yt_dlp

    original_format = ydl_opts.get("format")
    formats_to_try = [f for f in [original_format, "bv*+ba/b", "best"] if f]
    seen_f: set = set()
    formats_to_try = [f for f in formats_to_try if not (f in seen_f or seen_f.add(f))]

    attempts = [
        {"extractor_args": None},
        {"extractor_args": {"youtube": {"player_client": ["web"]}}},
        {"extractor_args": {"youtube": {"player_client": ["android"]}}},
        {"extractor_args": {"youtube": {"player_client": ["web"], "formats": ["missing_pot"]}}},
        {"extractor_args": {"youtube": {"player_client": ["android"], "formats": ["missing_pot"]}}},
    ]

    last_error = None
    for attempt in attempts:
        for fmt in formats_to_try:
            try:
                attempt_opts = dict(ydl_opts)
                attempt_opts["format"] = fmt
                if attempt["extractor_args"] is not None:
                    attempt_opts["extractor_args"] = attempt["extractor_args"]
                attempt_opts["extractor_args"] = merge_pot_provider(attempt_opts.get("extractor_args"))
                with yt_dlp.YoutubeDL(attempt_opts) as ydl:
                    info = ydl.extract_info(url, download=True)
                    return info, ydl.prepare_filename(info)
            except Exception as e:
                last_error = e
                continue

    raise RuntimeError(str(last_error) if last_error else "Download failed")


def run_download(job_id: str, url: str, ydl_opts: dict):
    """Background thread: run yt-dlp download and update job store."""
    jobs[job_id]["status"] = "downloading"
    jobs[job_id]["progress"] = 0

    def progress_hook(d):
        if d["status"] == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            downloaded = d.get("downloaded_bytes", 0)
            if total > 0:
                pct = int(downloaded / total * 100)
                jobs[job_id]["progress"] = pct
                jobs[job_id]["speed"] = d.get("speed", 0)
                jobs[job_id]["eta"] = d.get("eta", 0)
        elif d["status"] == "finished":
            jobs[job_id]["progress"] = 100
            jobs[job_id]["filename"] = d.get("filename", "")

    ydl_opts["progress_hooks"] = [progress_hook]
    ydl_opts.setdefault("retries", 5)
    ydl_opts.setdefault("fragment_retries", 5)
    ydl_opts.setdefault("socket_timeout", 30)

    try:
        info, filename = _download_with_fallback(url, ydl_opts)
        jobs[job_id]["status"] = "completed"
        jobs[job_id]["progress"] = 100
        jobs[job_id]["title"] = info.get("title", "")
        jobs[job_id]["filename"] = filename
    except Exception as e:
        jobs[job_id]["status"] = "error"
        jobs[job_id]["error"] = tp.friendly_error(str(e))


# ── Translate / Dub pipeline (real work lives in translate_pipeline.py) ────────
ASSEMBLYAI_API_KEY = os.environ.get("ASSEMBLYAI_API_KEY", "").strip()
UPLOAD_DIR = DOWNLOAD_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
WORK_DIR = DOWNLOAD_DIR / "jobs"
WORK_DIR.mkdir(parents=True, exist_ok=True)
_translate_lock = threading.Semaphore(1)   # one heavy job at a time (Railway has little RAM/CPU)


def run_translate_job(job_id: str, url: Optional[str], mode: str, target_lang: str, voice: str,
                      subtitle_output: str = "burn", with_subtitles: bool = True,
                      local_file: Optional[str] = None, title: str = ""):
    """Background thread: (download) -> speech-to-text -> translate -> subtitles and/or synced voice."""
    job = jobs[job_id]

    def progress(stage: str, pct: int):
        job["stage"] = stage
        job["progress"] = max(job.get("progress", 0), min(99, int(pct)))

    try:
        job["status"] = "downloading"
        progress("queued", 1)
        with _translate_lock:
            if local_file:
                video_path = Path(local_file)
                job["title"] = title or video_path.stem
            else:
                progress("downloading", 5)
                srt_only = mode == "subtitle" and subtitle_output == "srt"
                h = tp.MAX_HEIGHT or 720
                ydl_opts = with_cookies({
                    "outtmpl": str(DOWNLOAD_DIR / "%(title).60B [%(id)s].%(ext)s"),
                    "quiet": True,
                    "no_warnings": True,
                    "noplaylist": True,
                    # .srt only -> sound is enough (much smaller download).
                    # Otherwise a small video: it is re-encoded at this size anyway.
                    "format": "ba/b" if srt_only else f"bv*[height<={h}]+ba/b[height<={h}]/bv*+ba/b",
                    "retries": 5,
                    "socket_timeout": 30,
                    "concurrent_fragment_downloads": 4,
                })
                if not srt_only:
                    ydl_opts["merge_output_format"] = "mp4"
                info, video_file = _download_with_fallback(url, ydl_opts)
                video_path = Path(video_file)
                if not video_path.exists():   # merged output may have a different extension
                    alt = video_path.with_suffix(".mp4")
                    video_path = alt if alt.exists() else video_path
                job["title"] = info.get("title", "")
            progress("downloading", 30)

            want_voice = mode == "dub"
            want_burn = (mode == "dub" and with_subtitles) or (mode == "subtitle" and subtitle_output != "srt")
            res = tp.process_video(
                video_path, WORK_DIR / job_id,
                target_lang=target_lang or "km", want_voice=want_voice, want_burn=want_burn,
                voice=voice, assemblyai_key=ASSEMBLYAI_API_KEY, progress=progress,
                base_name=job.get("title") or video_path.stem,
            )

        job["files"] = {k: str(res[k]) for k in ("video", "srt", "srt_original") if res.get(k)}
        job["filename"] = job["files"].get("video") or job["files"]["srt"]
        job["engine"] = res["engine"]
        job["detected_language"] = res["language"]
        job["status"] = "completed"
        job["stage"] = "done"
        job["progress"] = 100
    except Exception as e:
        job["status"] = "error"
        job["error"] = tp.friendly_error(str(e))
    finally:
        if local_file:
            Path(local_file).unlink(missing_ok=True)


# ── Endpoints ──────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {
        "status": "ok",
        "message": "MediaVault backend is running",
        "youtube_cookies_configured": Path(COOKIES_FILE).exists() and Path(COOKIES_FILE).stat().st_size > 0,
        "pot_provider_configured": bool(POT_PROVIDER_URL),
        "assemblyai_configured": bool(ASSEMBLYAI_API_KEY),
        "gemini_configured": bool(os.environ.get("GEMINI_API_KEY", "").strip()),
        "upload_supported": True,
    }


@app.post("/media-info")
def media_info(req: MediaInfoRequest):
    import yt_dlp

    ydl_opts_base = with_cookies({
        "quiet": True,
        "no_warnings": True,
        "skip_download": True,
        "noplaylist": True,
    })

    attempts = [
        None,
        {"youtube": {"player_client": ["web"]}},
        {"youtube": {"player_client": ["android"]}},
        {"youtube": {"player_client": ["web"], "formats": ["missing_pot"]}},
        {"youtube": {"player_client": ["android"], "formats": ["missing_pot"]}},
    ]
    info = None
    last_error: Exception | None = None
    for extractor_args in attempts:
        try:
            opts = dict(ydl_opts_base)
            if extractor_args is not None:
                opts["extractor_args"] = extractor_args
            opts["extractor_args"] = merge_pot_provider(opts.get("extractor_args"))
            with yt_dlp.YoutubeDL(opts) as ydl:
                info = ydl.extract_info(req.url, download=False)
            break
        except Exception as e:
            last_error = e
            continue
    if info is None:
        raise HTTPException(status_code=400, detail=str(last_error) if last_error else "Failed to fetch media info")

    raw_formats = info.get("formats", [])
    formats = []
    seen = set()
    for f in raw_formats:
        label = f.get("format_note") or f.get("resolution") or f.get("format_id", "")
        ext = f.get("ext", "")
        fid = f.get("format_id", "")
        key = f"{label}-{ext}"
        if key in seen:
            continue
        seen.add(key)
        filesize = f.get("filesize") or f.get("filesize_approx") or 0
        formats.append({
            "format_id": fid,
            "label": label,
            "ext": ext,
            "resolution": f.get("resolution", ""),
            "fps": f.get("fps"),
            "vcodec": f.get("vcodec", ""),
            "acodec": f.get("acodec", ""),
            "filesize": filesize,
            "filesize_mb": round(filesize / 1024 / 1024, 2) if filesize else None,
        })

    return {
        "title": info.get("title", ""),
        "duration": format_duration(info.get("duration", 0)),
        "duration_seconds": info.get("duration", 0),
        "thumbnail": info.get("thumbnail", ""),
        "channel": info.get("uploader", info.get("channel", "")),
        "view_count": info.get("view_count", 0),
        "upload_date": info.get("upload_date", ""),
        "description": info.get("description", "")[:500] if info.get("description") else "",
        "webpage_url": info.get("webpage_url", req.url),
        "formats": formats,
    }


@app.post("/save")
def save(req: SaveRequest, background_tasks: BackgroundTasks):
    job_id = str(uuid.uuid4())

    output_template = str(DOWNLOAD_DIR / (req.output_name or "%(title)s.%(ext)s"))

    ydl_opts: dict = with_cookies({
        "outtmpl": output_template,
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
    })

    if req.audio_only:
        ydl_opts["format"] = "bestaudio/best"
        ydl_opts["postprocessors"] = [{
            "key": "FFmpegExtractAudio",
            "preferredcodec": "mp3",
            "preferredquality": "192",
        }]
    else:
        # use the quality the user picked; _download_with_fallback retries "bv*+ba/b" if it fails
        ydl_opts["format"] = req.format_id or "bv*+ba/b"
        ydl_opts["merge_output_format"] = "mp4"

    jobs[job_id] = {
        "status": "queued",
        "progress": 0,
        "url": req.url,
        "speed": 0,
        "eta": 0,
        "filename": "",
        "error": "",
    }

    t = threading.Thread(
        target=run_download,
        args=(job_id, req.url, ydl_opts),
        daemon=True,
    )
    t.start()

    return {"job_id": job_id, "status": "queued", "download_dir": str(DOWNLOAD_DIR)}


@app.post("/translate-video")
def translate_video(req: TranslateVideoRequest):
    """
    Download a video and produce a translated version:
      mode="subtitle" -> translated subtitles burned into the video (or only the .srt)
      mode="dub"      -> translated voice synced to each line (+ subtitles if with_subtitles)
    Poll /save-progress/{job_id}; fetch with /download/{job_id}?file=video|srt|srt_original.
    """
    if req.mode not in ("subtitle", "dub"):
        raise HTTPException(status_code=400, detail="mode must be 'subtitle' or 'dub'")
    target = req.target_lang or "km"
    job_id = _new_translate_job(req.url, req.mode, target)
    threading.Thread(
        target=run_translate_job,
        args=(job_id, req.url, req.mode, target, tp.pick_voice(target, req.gender, req.voice),
              req.subtitle_output or "burn", bool(req.with_subtitles)),
        daemon=True,
    ).start()
    return {"job_id": job_id, "status": "queued", "mode": req.mode}


MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "1024"))


@app.post("/translate-upload")
async def translate_upload(
    file: UploadFile = File(...),
    mode: str = Form("subtitle"),
    target_lang: str = Form("km"),
    subtitle_output: str = Form("burn"),
    gender: str = Form("female"),
    with_subtitles: bool = Form(True),
):
    """Same as /translate-video, but for a video file uploaded from the user's phone/computer."""
    if mode not in ("subtitle", "dub"):
        raise HTTPException(status_code=400, detail="mode must be 'subtitle' or 'dub'")
    name = Path(file.filename or "video.mp4").name
    ext = Path(name).suffix.lower() or ".mp4"
    dest = UPLOAD_DIR / f"{uuid.uuid4().hex}{ext}"
    size = 0
    with open(dest, "wb") as out:
        while chunk := await file.read(1 << 20):
            size += len(chunk)
            if size > MAX_UPLOAD_MB * 1024 * 1024:
                out.close()
                dest.unlink(missing_ok=True)
                raise HTTPException(status_code=413, detail=f"File is too big (max {MAX_UPLOAD_MB} MB)")
            out.write(chunk)
    job_id = _new_translate_job(f"upload:{name}", mode, target_lang)
    threading.Thread(
        target=run_translate_job,
        args=(job_id, None, mode, target_lang, tp.pick_voice(target_lang, gender, None),
              subtitle_output, with_subtitles, str(dest), Path(name).stem),
        daemon=True,
    ).start()
    return {"job_id": job_id, "status": "queued", "mode": mode}


def _new_translate_job(url: str, mode: str, target: str) -> str:
    job_id = str(uuid.uuid4())
    jobs[job_id] = {
        "status": "queued",
        "stage": "queued",
        "progress": 0,
        "url": url,
        "mode": mode,
        "target_lang": target,
        "filename": "",
        "files": {},
        "error": "",
    }
    return job_id


@app.get("/save-progress/{job_id}")
def save_progress(job_id: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    return jobs[job_id]


@app.get("/download/{job_id}")
def download_file(job_id: str, file: Optional[str] = None, inline: bool = False):
    """file = video | srt | srt_original (translate jobs). Default: the main output."""
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    job = jobs[job_id]
    if job.get("status") != "completed":
        raise HTTPException(status_code=409, detail=f"Job is not completed yet (status: {job.get('status')})")
    file_path = (job.get("files") or {}).get(file) if file else job.get("filename")
    if not file_path or not Path(file_path).exists():
        raise HTTPException(status_code=404, detail="Output file no longer exists on the server")
    p = Path(file_path)
    media = {".mp4": "video/mp4", ".srt": "text/plain; charset=utf-8", ".mp3": "audio/mpeg"}.get(
        p.suffix.lower(), "application/octet-stream")
    return FileResponse(
        path=file_path,
        filename=p.name,
        media_type=media if inline else "application/octet-stream",
        content_disposition_type="inline" if inline else "attachment",
    )


@app.post("/trim")
def trim(req: TrimRequest):
    input_path = Path(req.file_path)
    if not input_path.exists():
        raise HTTPException(status_code=404, detail=f"File not found: {req.file_path}")

    suffix = input_path.suffix
    out_name = req.output_name or f"{input_path.stem}_trimmed{suffix}"
    output_path = DOWNLOAD_DIR / out_name

    cmd = [
        "ffmpeg", "-y",
        "-i", str(input_path),
        "-ss", req.start_time,
        "-to", req.end_time,
        "-c", "copy",
        str(output_path),
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if result.returncode != 0:
            raise HTTPException(status_code=500, detail=f"ffmpeg error: {result.stderr[-500:]}")
    except FileNotFoundError:
        raise HTTPException(status_code=500, detail="ffmpeg not found. Install ffmpeg and add it to PATH.")
    except subprocess.TimeoutExpired:
        raise HTTPException(status_code=500, detail="ffmpeg timed out")

    return {"status": "completed", "output_path": str(output_path), "output_name": out_name}


@app.post("/translate-subtitle")
def translate_subtitle(req: TranslateSubtitleRequest):
    try:
        MAX_CHUNK = 4500
        text = req.text
        src = req.source_lang or "auto"
        chunks = [text[i:i + MAX_CHUNK] for i in range(0, len(text), MAX_CHUNK)] or [""]
        translated = " ".join(tp._google_call(c, src, req.target_lang) for c in chunks)

        return {
            "status": "ok",
            "source_lang": req.source_lang,
            "target_lang": req.target_lang,
            "original": req.text,
            "translated": translated,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/dub-audio")
def dub_audio(req: DubAudioRequest):
    video_path = Path(req.video_path)
    audio_path = Path(req.audio_path)

    if not video_path.exists():
        raise HTTPException(status_code=404, detail=f"Video not found: {req.video_path}")
    if not audio_path.exists():
        raise HTTPException(status_code=404, detail=f"Audio not found: {req.audio_path}")

    out_name = req.output_name or f"{video_path.stem}_dubbed.mp4"
    output_path = DOWNLOAD_DIR / out_name

    cmd = [
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-i", str(audio_path),
        "-c:v", "copy",
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-shortest",
        str(output_path),
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if result.returncode != 0:
            raise HTTPException(status_code=500, detail=f"ffmpeg error: {result.stderr[-500:]}")
    except FileNotFoundError:
        raise HTTPException(status_code=500, detail="ffmpeg not found. Install ffmpeg and add it to PATH.")
    except subprocess.TimeoutExpired:
        raise HTTPException(status_code=500, detail="ffmpeg timed out")

    return {"status": "completed", "output_path": str(output_path), "output_name": out_name}


# ── Dev entry point ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
