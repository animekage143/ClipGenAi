import os, uuid, subprocess
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from faster_whisper import WhisperModel

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
UPLOADS, OUTPUTS = DATA / 'uploads', DATA / 'outputs'
for p in (UPLOADS, OUTPUTS): p.mkdir(parents=True, exist_ok=True)
app = FastAPI(title='ClipGenius AI API', version='0.1.0')
app.add_middleware(CORSMiddleware, allow_origins=['*'], allow_methods=['*'], allow_headers=['*'])
_model = None

def get_model():
    global _model
    if _model is None:
        _model = WhisperModel(os.getenv('WHISPER_MODEL', 'small'), device=os.getenv('WHISPER_DEVICE', 'cpu'), compute_type=os.getenv('WHISPER_COMPUTE_TYPE', 'int8'))
    return _model

def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode: raise RuntimeError(p.stderr[-2500:])
    return p.stdout.strip()

def duration(path):
    return float(run(['ffprobe','-v','error','-show_entries','format=duration','-of','default=noprint_wrappers=1:nokey=1',str(path)]))

def transcribe(path):
    segments, info = get_model().transcribe(str(path), beam_size=5, vad_filter=True)
    rows = [{'start':float(s.start),'end':float(s.end),'text':(s.text or '').strip()} for s in segments if (s.text or '').strip()]
    return rows, info.language or 'unknown'

HOOKS = ['secret','mistake','surprising','shocking','important','best','worst','never','always','because','why','how','tip','trick','सच','गलती','क्यों','कैसे','सबसे','जरूरी','ध्यान','सीख','कमाल','लेकिन']
def choose_clips(segments, total, length, limit):
    candidates=[]; start=0.0; step=max(10,length//2)
    while start < total:
        end=min(total,start+length)
        selected=[s for s in segments if s['end']>start and s['start']<end]
        text=' '.join(s['text'] for s in selected).strip(); words=len(text.split())
        if words>=12:
            low=text.lower(); hits=sum(1 for w in HOOKS if w in low)
            density=words/max(1,end-start)
            score=min(density,3.5)*10 + hits*4 + min(words,100)*0.08
            candidates.append({'start':round(start,2),'end':round(end,2),'duration':round(end-start,2),'score':round(score,2),'text':text[:1200]})
        start+=step
    candidates.sort(key=lambda x:x['score'],reverse=True); chosen=[]
    for c in candidates:
        if all(abs(c['start']-x['start'])>=length*.65 for x in chosen): chosen.append(c)
        if len(chosen)>=limit: break
    return sorted(chosen,key=lambda x:x['start'])

def stamp(t):
    ms=int(t*1000); h,ms=divmod(ms,3600000); m,ms=divmod(ms,60000); s,ms=divmod(ms,1000)
    return f'{h:02}:{m:02}:{s:02},{ms:03}'

def export_clip(src, clip, segments, outdir, i, aspect):
    a,b=clip['start'],clip['end']; stem=f'clip_{i:02d}'; srt=outdir/f'{stem}.srt'; mp4=outdir/f'{stem}.mp4'
    lines=[]; n=1
    for seg in segments:
        x,y=max(a,seg['start']),min(b,seg['end'])
        if y>x: lines += [str(n),f'{stamp(x-a)} --> {stamp(y-a)}',seg['text'],'']; n+=1
    srt.write_text('\n'.join(lines),encoding='utf-8')
    vf={'9:16':'scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920','1:1':'scale=1080:1080:force_original_aspect_ratio=increase,crop=1080:1080','16:9':'scale=1920:1080:force_original_aspect_ratio=decrease,pad=1920:1080:(ow-iw)/2:(oh-ih)/2'}[aspect]
    sub=str(srt).replace('\\','/').replace(':',r'\:')
    vf += f",subtitles='{sub}':force_style='FontSize=18,Outline=2,Shadow=1,Alignment=2,MarginV=55'"
    run(['ffmpeg','-y','-ss',str(a),'-i',str(src),'-t',str(b-a),'-vf',vf,'-c:v','libx264','-preset','veryfast','-crf','23','-c:a','aac','-b:a','128k','-movflags','+faststart',str(mp4)])
    return mp4

@app.get('/api/health')
def health(): return {'ok':True,'service':'ClipGenius AI','version':'0.1.0'}

@app.post('/api/clip')
async def create_clips(file:UploadFile=File(...), clip_length:int=Form(30), clip_count:int=Form(5), aspect:str=Form('9:16')):
    if clip_length not in (30,60,90): raise HTTPException(400,'clip_length must be 30, 60, or 90')
    if not 1<=clip_count<=10: raise HTTPException(400,'clip_count must be between 1 and 10')
    if aspect not in ('9:16','1:1','16:9'): raise HTTPException(400,'aspect must be 9:16, 1:1, or 16:9')
    ext=Path(file.filename or 'video.mp4').suffix.lower()
    if ext not in ('.mp4','.mov','.mkv','.webm','.m4v'): raise HTTPException(400,'Supported formats: MP4, MOV, MKV, WEBM, M4V')
    job=uuid.uuid4().hex[:12]; src=UPLOADS/f'{job}{ext}'; out=OUTPUTS/job; out.mkdir(parents=True,exist_ok=True)
    src.write_bytes(await file.read())
    try:
        total=duration(src)
        if total>7200: raise HTTPException(413,'MVP supports videos up to 2 hours')
        segments,lang=transcribe(src); clips=choose_clips(segments,total,clip_length,clip_count)
        if not clips: raise HTTPException(422,'Not enough spoken content found to create clips')
        result=[]
        for i,c in enumerate(clips,1):
            mp4=export_clip(src,c,segments,out,i,aspect); result.append({**c,'file':f'/outputs/{job}/{mp4.name}'})
        return {'job_id':job,'detected_language':lang,'clips':result,'note':'Transcript-based MVP ranking; review clips before publishing.'}
    except HTTPException: raise
    except Exception as e: raise HTTPException(500,f'Processing failed: {e}')

app.mount('/outputs',StaticFiles(directory=OUTPUTS),name='outputs')
