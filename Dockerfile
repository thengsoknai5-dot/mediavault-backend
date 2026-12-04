FROM python:3.10-slim

RUN apt-get update && apt-get install -y \
    nodejs \
    npm \
    wget \
    xz-utils \
    && rm -rf /var/lib/apt/lists/*

# Full static ffmpeg build (BtbN). Debian's ffmpeg draws Khmer subtitles with
# broken letter order (no complex text shaping), this build shapes Khmer correctly.
RUN wget -q -O /tmp/ff.tar.xz \
      https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-linux64-gpl.tar.xz \
    && mkdir /tmp/ff && tar -xJf /tmp/ff.tar.xz -C /tmp/ff --strip-components=1 \
    && mv /tmp/ff/bin/ffmpeg /tmp/ff/bin/ffprobe /usr/local/bin/ \
    && rm -rf /tmp/ff /tmp/ff.tar.xz \
    && ffmpeg -hide_banner -version | head -n 1

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# yt-dlp is NOT version-pinned in requirements.txt on purpose: YouTube changes
# how it serves video pages very frequently (sometimes daily), and each yt-dlp
# release patches whatever broke. Without this explicit upgrade step, Docker's
# layer cache would keep reusing whatever yt-dlp version was installed on the
# very first build forever, since requirements.txt itself never changes. This
# step runs after COPY . . so it re-executes on every deploy regardless of
# cache, always fetching the newest yt-dlp from PyPI.
RUN pip install --no-cache-dir --upgrade yt-dlp edge-tts

CMD ["python", "main.py"]
