"""
Real video translation pipeline used by /translate-video and /translate-upload.

  speech-to-text  : AssemblyAI (cloud, if ASSEMBLYAI_API_KEY) or faster-whisper (if installed, e.g. on a PC)
  translate       : Gemini (if GEMINI_API_KEY) = natural Khmer by meaning; otherwise Google Translate
                    -> never silently returns the original English as "translation"
  voice           : edge-tts neural voices, one clip per subtitle, placed at the right time
  subtitles       : burned with a bundled Khmer font (Noto Sans Khmer), so Khmer never shows as boxes
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
import wave
from pathlib import Path
from typing import Callable

FONTS_DIR = Path(__file__).resolve().parent / "fonts"
SUB_FONT = "Noto Sans Khmer"
TTS_RATE = 24000

LANG_NAMES = {
    "km": "Khmer", "en": "English", "zh": "Chinese (Simplified)", "zh-CN": "Chinese (Simplified)",
    "ja": "Japanese", "vi": "Vietnamese", "th": "Thai", "ko": "Korean", "fr": "French", "es": "Spanish",
    "de": "German", "ar": "Arabic", "pt": "Portuguese", "ru": "Russian", "hi": "Hindi", "id": "Indonesian",
}

VOICES = {
    "km": ("km-KH-SreymomNeural", "km-KH-PisethNeural"),
    "en": ("en-US-JennyNeural", "en-US-GuyNeural"),
    "zh": ("zh-CN-XiaoxiaoNeural", "zh-CN-YunxiNeural"),
    "ja": ("ja-JP-NanamiNeural", "ja-JP-KeitaNeural"),
    "vi": ("vi-VN-HoaiMyNeural", "vi-VN-NamMinhNeural"),
    "th": ("th-TH-PremwadeeNeural", "th-TH-NiwatNeural"),
    "ko": ("ko-KR-SunHiNeural", "ko-KR-InJoonNeural"),
    "fr": ("fr-FR-DeniseNeural", "fr-FR-HenriNeural"),
    "es": ("es-ES-ElviraNeural", "es-ES-AlvaroNeural"),
    "de": ("de-DE-KatjaNeural", "de-DE-ConradNeural"),
    "ar": ("ar-SA-ZariyahNeural", "ar-SA-HamedNeural"),
    "pt": ("pt-BR-FranciscaNeural", "pt-BR-AntonioNeural"),
    "ru": ("ru-RU-SvetlanaNeural", "ru-RU-DmitryNeural"),
    "hi": ("hi-IN-SwaraNeural", "hi-IN-MadhurNeural"),
    "id": ("id-ID-GadisNeural", "id-ID-ArdiNeural"),
}

Progress = Callable[[str, int], None]   # (stage, percent 0-100)


def pick_voice(target_lang: str, gender: str | None, voice: str | None) -> str:
    female, male = VOICES.get(target_lang, VOICES["km"])
    if gender:
        return male if gender.lower() == "male" else female
    if voice and voice in (female, male):
        return voice
    return female


def friendly_error(msg: str) -> str:
    low = msg.lower()
    if "confirm you" in low and "bot" in low or "sign in to confirm" in low:
        return ("YouTube blocked the server (\"confirm you're not a bot\"). Fix: update YouTube cookies in "
                "Settings, or download the video yourself and use \"Upload video\" instead.")
    if "private video" in low or "login required" in low:
        return "This video is private or needs login, so the server cannot download it."
    return msg


# --------------------------------------------------------------------------- tools

def run_ffmpeg(args: list[str], cwd: Path | None = None, timeout: int = 3600) -> None:
    p = subprocess.run(["ffmpeg", "-y", "-hide_banner", "-loglevel", "error", *args], cwd=cwd,
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg error: {p.stderr[-600:]}")


def probe(path: Path) -> tuple[float, bool, int]:
    """(duration seconds, has audio, video height) from one ffmpeg call."""
    p = subprocess.run(["ffmpeg", "-hide_banner", "-i", str(path)], capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    m = re.search(r"Duration:\s*(\d+):(\d+):([\d.]+)", p.stderr)
    dur = int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]) if m else 0.0
    h = re.search(r"Video:.*?\b\d{2,5}x(\d{2,5})\b", p.stderr)
    return dur, "Audio:" in p.stderr, int(h[1]) if h else 0


def media_duration(path: Path) -> float:
    return probe(path)[0]


def has_audio(path: Path) -> bool:
    return probe(path)[1]


# Burned-subtitle videos are re-encoded; on a small free server that is the slowest step.
# 480p + "ultrafast" is about 4x faster than 720p + "veryfast" and still clear on a phone.
MAX_HEIGHT = int(os.environ.get("VIDEO_HEIGHT", "480"))
X264_PRESET = os.environ.get("X264_PRESET", "ultrafast")


# --------------------------------------------------------------------------- speech to text

def transcribe(audio_path: Path, assemblyai_key: str) -> tuple[list[dict], str]:
    if assemblyai_key:
        return _transcribe_assemblyai(audio_path, assemblyai_key)
    try:
        return _transcribe_whisper(audio_path)
    except ImportError:
        raise RuntimeError("No speech-to-text available: set ASSEMBLYAI_API_KEY (or install faster-whisper).")


def _transcribe_assemblyai(audio_path: Path, key: str) -> tuple[list[dict], str]:
    import requests
    base = "https://api.assemblyai.com/v2"
    headers = {"authorization": key}
    with open(audio_path, "rb") as f:
        up = requests.post(f"{base}/upload", headers=headers, data=f, timeout=600)
    up.raise_for_status()
    create = requests.post(f"{base}/transcript", headers=headers, timeout=30, json={
        "audio_url": up.json()["upload_url"],
        "language_detection": True,
        "speech_models": ["universal"],
        "punctuate": True,
        "format_text": True,
    })
    if create.status_code == 400 and "speech_models" in create.text:   # older API: retry without it
        create = requests.post(f"{base}/transcript", headers=headers, timeout=30, json={
            "audio_url": up.json()["upload_url"], "language_detection": True})
    create.raise_for_status()
    url = f"{base}/transcript/{create.json()['id']}"
    data: dict = {}
    for _ in range(1200):         # up to 1 hour
        data = requests.get(url, headers=headers, timeout=30).json()
        if data.get("status") == "completed":
            break
        if data.get("status") == "error":
            raise RuntimeError(f"AssemblyAI error: {data.get('error')}")
        time.sleep(3)
    else:
        raise RuntimeError("Speech-to-text timed out")

    # Sentences, then split long ones by words so subtitles stay short.
    sents = requests.get(f"{url}/sentences", headers=headers, timeout=60).json().get("sentences", [])
    segs: list[dict] = []
    for s in sents:
        words = [{"start": w["start"] / 1000, "end": w["end"] / 1000, "word": " " + w["text"]}
                 for w in s.get("words", [])]
        segs.extend(_split_long(s["start"] / 1000, s["end"] / 1000, s["text"].strip(), words))
    return [s for s in segs if s["text"]], data.get("language_code") or "en"


def _transcribe_whisper(audio_path: Path) -> tuple[list[dict], str]:
    from faster_whisper import WhisperModel   # ImportError if not installed
    model = WhisperModel(os.environ.get("WHISPER_MODEL", "medium"), device="cpu", compute_type="int8")
    seg_iter, info = model.transcribe(str(audio_path), beam_size=5, vad_filter=True,
                                      condition_on_previous_text=False, word_timestamps=True)
    segs: list[dict] = []
    for s in seg_iter:
        words = [{"start": w.start, "end": w.end, "word": w.word} for w in (s.words or [])]
        segs.extend(_split_long(s.start, s.end, s.text.strip(), words))
    return [s for s in segs if s["text"]], info.language


def _split_long(start: float, end: float, text: str, words: list[dict],
                max_len: float = 7.0, max_chars: int = 90) -> list[dict]:
    if ((end - start) <= max_len and len(text) <= max_chars) or not words:
        return [{"start": start, "end": end, "text": text}]
    out, cur = [], []
    for w in words:
        cur.append(w)
        piece = "".join(x["word"] for x in cur).strip()
        span = cur[-1]["end"] - cur[0]["start"]
        if (piece.endswith((".", "?", "!")) or (piece.endswith((",", ";", ":")) and span > 3.0)
                or span >= max_len or len(piece) >= max_chars):
            out.append({"start": cur[0]["start"], "end": cur[-1]["end"], "text": piece})
            cur = []
    if cur:
        piece = "".join(x["word"] for x in cur).strip()
        if out and (cur[-1]["end"] - cur[0]["start"]) < 1.0 and len(piece) < 15:
            out[-1]["end"] = cur[-1]["end"]
            out[-1]["text"] += " " + piece
        else:
            out.append({"start": cur[0]["start"], "end": cur[-1]["end"], "text": piece})
    return out


# --------------------------------------------------------------------------- translate

def translate_segments(segs: list[dict], target: str, src: str, progress: Progress) -> str:
    """Fills seg['translation'] for every segment. Returns the engine name. Raises on failure."""
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    gemini_err = ""
    if key:
        try:
            _translate_gemini(segs, target, src, key, progress)
            return "Gemini AI"
        except Exception as e:
            gemini_err = str(e)
            print(f"[translate] Gemini failed, using Google: {e}", flush=True)
    try:
        _translate_google(segs, target, src)
    except Exception as e:
        raise RuntimeError(f"Gemini failed ({gemini_err[:200]}). Then: {e}" if gemini_err else str(e))
    return "Google Translate"


_GEMINI_MODELS = [m for m in [os.environ.get("GEMINI_MODEL", "").strip(), "gemini-3.8-flash",
                               "gemini-flash-latest"] if m]
_gemini_discovered = False


def _discover_gemini_models(key: str) -> None:
    """Ask Google which models this key can use, and add the 'flash' ones (newest first)."""
    global _gemini_discovered
    if _gemini_discovered:
        return
    _gemini_discovered = True
    try:
        req = urllib.request.Request("https://generativelanguage.googleapis.com/v1beta/models?pageSize=200",
                                     headers={"x-goog-api-key": key})
        with urllib.request.urlopen(req, timeout=30) as r:
            models = json.loads(r.read()).get("models", [])
    except Exception as e:
        print(f"[gemini] could not list models: {e}", flush=True)
        return

    def version(name: str) -> float:
        m = re.search(r"gemini-(\d+(?:\.\d+)?)", name)
        return float(m[1]) if m else 0.0

    names = [m["name"].split("/", 1)[-1] for m in models
             if "generateContent" in m.get("supportedGenerationMethods", [])]
    flash = [n for n in names if "flash" in n and not any(x in n for x in ("image", "tts", "audio", "live", "thinking"))]
    flash.sort(key=lambda n: (version(n), "lite" not in n, "preview" not in n and "exp" not in n), reverse=True)
    for n in flash:
        if n not in _GEMINI_MODELS:
            _GEMINI_MODELS.append(n)
    print(f"[gemini] models to try: {_GEMINI_MODELS[:6]}", flush=True)


_gemini_no_thinking = True   # "thinking" makes flash models several times slower; not needed for subtitles


def _gemini_body(prompt: str) -> bytes:
    cfg: dict = {"responseMimeType": "application/json", "temperature": 0.3}
    if _gemini_no_thinking:
        cfg["thinkingConfig"] = {"thinkingBudget": 0}
    return json.dumps({"contents": [{"role": "user", "parts": [{"text": prompt}]}],
                       "generationConfig": cfg}).encode()


def _gemini_call(prompt: str, key: str) -> str:
    global _gemini_no_thinking
    _discover_gemini_models(key)
    last = ""
    for model in list(_GEMINI_MODELS):
        for attempt in range(4):
            req = urllib.request.Request(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                data=_gemini_body(prompt), headers={"Content-Type": "application/json", "x-goog-api-key": key},
                method="POST")
            try:
                with urllib.request.urlopen(req, timeout=180) as r:
                    parts = json.loads(r.read())["candidates"][0]["content"]["parts"]
                if _GEMINI_MODELS[0] != model:          # remember the model that works
                    _GEMINI_MODELS.remove(model)
                    _GEMINI_MODELS.insert(0, model)
                return "".join(p.get("text", "") for p in parts)
            except urllib.error.HTTPError as e:
                msg = e.read()[:400].decode("utf-8", "replace")
                last = f"{model}: HTTP {e.code}: {msg[:200]}"
                if e.code == 404:
                    # Google often says which model to use instead: "...use models/gemini-x-flash..."
                    hint = re.search(r"models/(gemini-[\w.\-]+)", msg.replace(f"models/{model}", ""))
                    if hint and hint[1] not in _GEMINI_MODELS:
                        _GEMINI_MODELS.insert(_GEMINI_MODELS.index(model) + 1, hint[1])
                    break                               # model name not available -> try the next one
                if e.code == 400 and _gemini_no_thinking and "thinking" in msg.lower():
                    _gemini_no_thinking = False         # this model cannot turn thinking off -> send without it
                    print(f"[gemini] {model} rejects thinkingConfig; retrying without it", flush=True)
                    continue
                if e.code in (400, 401, 403):
                    raise RuntimeError(f"Gemini key problem: {last}")
            except Exception as e:
                last = f"{model}: {e}"
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(last)


def _translate_gemini(segs: list[dict], target: str, src: str, key: str, progress: Progress) -> None:
    name = LANG_NAMES.get(target, target)
    context = " ".join(s["text"] for s in segs)[:6000]
    khmer_rule = ("Use correct modern Cambodian Khmer spelling and natural spoken Khmer (not word-by-word "
                  "machine Khmer). Pick pronouns (ខ្ញុំ/យើង/អ្នក/បង/អូន) that fit the speaker.") if target == "km" else ""
    size = 60
    starts = list(range(0, len(segs), size))
    done = 0

    def one_chunk(i: int) -> None:
        nonlocal done
        chunk = segs[i:i + size]
        prev = "\n".join(f"- {s['text']}" for s in segs[max(0, i - 4):i]) or "(start)"
        lines = "\n".join(f"{i + j + 1}. {s['text']}" for j, s in enumerate(chunk))
        prompt = f"""You are a professional subtitle translator and native {name} speaker.
Translate these video subtitle lines (spoken language code: {src}) into {name}.
- Translate the meaning so it sounds like a real {name} speaker. {khmer_rule}
- Keep names, brands and numbers correct. Keep lines short like subtitles.
- Exactly one output per input number. Do not merge or skip. Fix obvious speech-recognition mistakes using context.

Video context: {context}

Lines just before these (for context only, do not translate):
{prev}

Translate:
{lines}

Return ONLY JSON: {{"lines": [{{"n": <number>, "t": "<translation>"}}]}}"""
        raw = re.sub(r"^```(?:json)?|```$", "", _gemini_call(prompt, key).strip(), flags=re.M).strip()
        data = json.loads(raw)
        got = {int(x["n"]): str(x["t"]).strip() for x in (data["lines"] if isinstance(data, dict) else data)}
        missing = []
        for j, s in enumerate(chunk):
            s["translation"] = got.get(i + j + 1, "")
            if not s["translation"]:
                missing.append(s)
        if missing:
            _translate_google(missing, target, src)
        done += len(chunk)
        progress("translating", 60 + int(15 * done / len(segs)))

    # chunks are sent to Gemini at the same time instead of one after another
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=min(4, len(starts))) as pool:
        for f in [pool.submit(one_chunk, i) for i in starts]:
            f.result()      # re-raise any error -> caller falls back to Google


def _google_call(text: str, src: str, target: str) -> str:
    data = urllib.parse.urlencode({"client": "gtx", "sl": src, "tl": target, "dt": "t", "q": text}).encode()
    req = urllib.request.Request("https://translate.googleapis.com/translate_a/single", data=data,
                                 headers={"User-Agent": "Mozilla/5.0",
                                          "Content-Type": "application/x-www-form-urlencoded;charset=utf-8"})
    last = None
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                j = json.loads(r.read().decode("utf-8"))
            return "".join(p[0] for p in j[0] if p and p[0])
        except Exception as e:
            last = e
            time.sleep(2 * (attempt + 1))
    if "429" in str(last):
        raise RuntimeError("Google Translate is blocking this server (too many requests). Fix: add a free "
                           "GEMINI_API_KEY in the server's environment variables (Render / Railway).")
    raise RuntimeError(f"Google Translate failed ({last}). Add GEMINI_API_KEY on the server for a reliable translator.")


def _share_text(text: str, n_parts: list[dict]) -> list[str]:
    if len(n_parts) == 1:
        return [text]
    weights = [max(1, len(p["text"])) for p in n_parts]
    total = sum(weights)
    breaks = [i for i, ch in enumerate(text) if ch in " ​"]
    out, start, acc = [], 0, 0
    for w in weights[:-1]:
        acc += w
        goal = round(len(text) * acc / total)
        cands = [b for b in breaks if b > start]
        cut = min(cands, key=lambda b: abs(b - goal)) if cands else len(text)
        out.append(text[start:cut].strip(" ​"))
        start = cut
    out.append(text[start:].strip(" ​"))
    return out if all(out) else [text] * len(n_parts)


def _translate_google(segs: list[dict], target: str, src: str) -> None:
    src = {"zh": "zh-CN", "he": "iw"}.get(src, src or "auto")
    tgt = {"zh": "zh-CN"}.get(target, target)
    # whole sentences together, so the meaning is not cut in half
    groups, cur = [], []
    for s in segs:
        cur.append(s)
        if len(cur) >= 4 or s["text"].rstrip().endswith((".", "?", "!", "…", "。", "？", "！")):
            groups.append(cur)
            cur = []
    if cur:
        groups.append(cur)

    def flush(batch):
        texts = [" ".join(s["text"] for s in g) for g in batch]
        parts = _google_call("\n".join(texts), src, tgt).split("\n")
        if len(parts) != len(batch):
            parts = []
            for t in texts:
                parts.append(_google_call(t, src, tgt))
                time.sleep(0.4)
        for g, t in zip(batch, parts):
            t = t.strip()
            if not t:
                raise RuntimeError(f"Translation came back empty for: {g[0]['text']!r}")
            for s, piece in zip(g, _share_text(t, g)):
                s["translation"] = piece

    batch, size = [], 0
    for g in groups:
        glen = sum(len(s["text"]) for s in g)
        if batch and (size + glen > 3500 or len(batch) >= 40):
            flush(batch)
            time.sleep(0.8)
            batch, size = [], 0
        batch.append(g)
        size += glen + 1
    if batch:
        flush(batch)


# --------------------------------------------------------------------------- subtitles

def _ts(t: float) -> str:
    ms = int(round(t * 1000))
    return f"{ms // 3600000:02}:{ms // 60000 % 60:02}:{ms // 1000 % 60:02},{ms % 1000:03}"


def write_srt(segs: list[dict], path: Path, key: str = "translation") -> None:
    rows = [f"{i}\n{_ts(s['start'])} --> {_ts(s['end'])}\n{(s.get(key) or s['text']).strip()}\n"
            for i, s in enumerate(segs, 1)]
    path.write_text("\n".join(rows), encoding="utf-8")


# --------------------------------------------------------------------------- voice

def _decode(path: Path, tempo: float = 1.0):
    import numpy as np
    args = ["ffmpeg", "-v", "error", "-i", str(path)]
    if tempo > 1.01:
        args += ["-af", f"atempo={tempo:.3f}"]
    p = subprocess.run(args + ["-f", "s16le", "-ac", "1", "-ar", str(TTS_RATE), "-"], capture_output=True)
    return (np.frombuffer(p.stdout, dtype=np.int16).astype(np.float32) / 32768.0) if p.returncode == 0 \
        else np.zeros(0, dtype=np.float32)


def make_voice_track(segs: list[dict], voice: str, work: Path, total: float, progress: Progress) -> Path:
    import edge_tts
    import numpy as np

    clips = work / "tts"
    clips.mkdir(exist_ok=True)
    done = 0

    async def speak(i: int, text: str, sem: asyncio.Semaphore):
        nonlocal done
        out, tmp = clips / f"{i:05}.mp3", clips / f"{i:05}.part"
        async with sem:
            for attempt in range(5):
                if not text or out.exists():
                    break
                try:
                    await asyncio.wait_for(edge_tts.Communicate(text, voice).save(str(tmp)), timeout=60)
                    if tmp.exists() and tmp.stat().st_size > 0:
                        tmp.replace(out)
                        break
                except Exception:
                    pass
                tmp.unlink(missing_ok=True)
                await asyncio.sleep(2 * (attempt + 1))
        done += 1
        progress("generating_speech", 75 + int(12 * done / len(segs)))

    async def all_clips():
        sem = asyncio.Semaphore(8)
        await asyncio.gather(*(speak(i, (s.get("translation") or "").strip(), sem) for i, s in enumerate(segs)))

    asyncio.run(all_clips())
    made = sum(1 for _ in clips.glob("*.mp3"))
    if made < max(1, len(segs) // 2):
        raise RuntimeError(f"Voice service failed ({made}/{len(segs)} lines). Please try again.")

    def load(i: int):
        clip = clips / f"{i:05}.mp3"
        if not clip.exists():
            return None
        nxt = segs[i + 1]["start"] if i + 1 < len(segs) else total
        slot = max(0.4, nxt - segs[i]["start"] - 0.05)  # may use the gap before the next line
        pcm = _decode(clip)
        if len(pcm) / TTS_RATE > slot:
            pcm = _decode(clip, min(1.6, len(pcm) / TTS_RATE / slot))   # speed up a little to fit
        return slot, pcm

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=4) as pool:      # decode clips in parallel
        loaded = list(pool.map(load, range(len(segs))))

    track = np.zeros(int((total + 5) * TTS_RATE), dtype=np.float32)
    for s, item in zip(segs, loaded):
        if item is None:
            continue
        slot, pcm = item
        limit = int((slot + 0.25) * TTS_RATE)
        if len(pcm) > limit:
            pcm = pcm[:limit].copy()
            fade = min(len(pcm), int(0.12 * TTS_RATE))
            pcm[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
        a = int(s["start"] * TTS_RATE)
        b = min(len(track), a + len(pcm))
        track[a:b] += pcm[: b - a]

    out = work / "voice.wav"
    with wave.open(str(out), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(TTS_RATE)
        w.writeframes((np.clip(track, -1, 1) * 32767).astype(np.int16).tobytes())
    return out


# --------------------------------------------------------------------------- render

def render(video: Path, work: Path, out_name: str, srt: Path | None, voice: Path | None) -> Path:
    """All paths relative to `work` so the ffmpeg subtitles filter needs no Windows/colon escaping."""
    args = ["-i", str(video.resolve())]
    if voice:
        args += ["-i", voice.name]
    if srt:
        (work / "fonts").mkdir(exist_ok=True)
        for f in FONTS_DIR.glob("*.ttf"):
            shutil.copy2(f, work / "fonts" / f.name)
        style = (f"FontName={SUB_FONT},FontSize=20,Bold=1,PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,"
                 "BorderStyle=1,Outline=2,Shadow=1,MarginV=28")
        height = probe(video)[2]
        scale = f"scale=-2:{MAX_HEIGHT}," if MAX_HEIGHT and height > MAX_HEIGHT else ""
        args += ["-vf", f"{scale}subtitles={srt.name}:fontsdir=fonts:shaping=complex:force_style='{style}'",
                 "-c:v", "libx264", "-preset", X264_PRESET, "-crf", "24", "-pix_fmt", "yuv420p",
                 "-threads", "0"]
    else:
        args += ["-c:v", "copy"]
    if voice:
        args += ["-filter_complex",
                 "[0:a]volume=0.15[o];[1:a]volume=1.6[d];[o][d]amix=inputs=2:duration=first:normalize=0[a]",
                 "-map", "0:v:0", "-map", "[a]"]
    else:
        args += ["-map", "0:v:0", "-map", "0:a:0?"]
    args += ["-c:a", "aac", "-b:a", "160k", "-ar", "44100", "-ac", "2", "-movflags", "+faststart", out_name]
    run_ffmpeg(args, cwd=work)
    return work / out_name


# --------------------------------------------------------------------------- full job

def process_video(video: Path, work: Path, *, target_lang: str, want_voice: bool, want_burn: bool,
                  voice: str, assemblyai_key: str, progress: Progress, base_name: str) -> dict:
    """Returns {"video": Path|None, "srt": Path, "srt_original": Path, "engine": str, "language": str}."""
    work.mkdir(parents=True, exist_ok=True)
    total, audio_ok, _ = probe(video)
    if not audio_ok:
        raise RuntimeError("This video has no sound, so there is nothing to translate.")

    progress("extracting_audio", 32)
    audio = work / "audio.mp3"
    run_ffmpeg(["-i", str(video), "-vn", "-ac", "1", "-ar", "16000", "-b:a", "64k", str(audio)])

    progress("transcribing", 40)
    segs, lang = transcribe(audio, assemblyai_key)
    if not segs:
        raise RuntimeError("No speech was found in this video.")

    progress("translating", 60)
    for s in segs:
        s["translation"] = ""
    engine = translate_segments(segs, target_lang, lang, progress)

    safe = re.sub(r"[^\w\- ]+", "", base_name).strip()[:60] or "video"
    srt = work / f"{safe}.{target_lang}.srt"
    srt_orig = work / f"{safe}.{lang}.srt"
    write_srt(segs, srt)
    write_srt(segs, srt_orig, key="text")
    (work / "segments.json").write_text(json.dumps(segs, ensure_ascii=False), encoding="utf-8")

    result = {"video": None, "srt": srt, "srt_original": srt_orig, "engine": engine, "language": lang}
    if not want_voice and not want_burn:
        return result

    voice_wav = None
    if want_voice:
        progress("generating_speech", 75)
        voice_wav = make_voice_track(segs, voice, work, total, progress)

    progress("burning_subtitles" if want_burn else "merging", 88)
    suffix = ("_khmer" if target_lang == "km" else f"_{target_lang}") + ("_dub" if want_voice else "_sub")
    result["video"] = render(video, work, f"{safe}{suffix}.mp4", srt if want_burn else None, voice_wav)
    return result
