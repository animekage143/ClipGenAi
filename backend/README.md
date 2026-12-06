# ClipGenius AI — backend MVP

This backend accepts a video, transcribes Hindi/English speech with Faster-Whisper, ranks transcript windows, and exports selected clips with burned-in subtitles using FFmpeg.

## Run locally
Requirements: Python 3.10/3.11, FFmpeg and FFprobe installed, 4GB+ RAM recommended.

```bash
cd backend
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload
```

Open http://localhost:8000/docs and test `POST /api/clip` with a video file, `clip_length` (30/60/90), `clip_count` (1-10), and `aspect` (9:16/1:1/16:9).

## Important
This is a working MVP backend, not a finished public SaaS. Clip ranking is a transparent transcript-based baseline, not a guarantee of virality. Before launch, add authentication, quotas, billing, background job workers, object storage, upload limits, rate limiting, automatic file deletion, restricted CORS, and a GPU worker for faster processing. The first Faster-Whisper run downloads its model. Users should only upload content they have rights to use.
