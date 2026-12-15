
from __future__ import annotations
import io, json, math, os, tempfile
from pathlib import Path
from typing import List

import numpy as np
import soundfile as sf
from scipy import signal
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse, Response, JSONResponse
from fastapi.staticfiles import StaticFiles

app = FastAPI(title="Vocal Mix AI MVP", version="0.1.0")

MAX_FILE_MB = 150
ALLOWED = {".wav", ".flac", ".aiff", ".aif"}

HTML = r"""<!doctype html>
<html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Vocal Mix AI</title>
<style>
:root{color-scheme:dark;font-family:system-ui,-apple-system,sans-serif;background:#10131a;color:#edf1f7}
body{max-width:980px;margin:32px auto;padding:0 18px}h1{font-size:30px;margin-bottom:4px}
.sub{color:#aab5c6;margin:0 0 24px}.panel{background:#191f2b;border:1px solid #30394a;border-radius:14px;padding:20px;margin:16px 0}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:14px}
label{display:block;font-size:14px;color:#c8d1df;margin:8px 0}
input,select,button{font:inherit}input[type=file],select{width:100%;padding:10px;background:#101722;border:1px solid #39465b;border-radius:8px;color:#fff}
input[type=range]{width:100%}button{background:#7c9cff;color:#10131a;font-weight:700;border:0;border-radius:9px;padding:12px 18px;cursor:pointer}
button:disabled{opacity:.5;cursor:wait}.hint{font-size:12px;color:#9eabc0}.status{white-space:pre-wrap;color:#b9d2ff;margin-top:12px}
.stat{background:#111722;border-radius:9px;padding:12px}.stat b{display:block;font-size:20px}
a{color:#a9c0ff} .pill{display:inline-block;padding:4px 8px;border-radius:20px;background:#26344c;color:#b9d2ff;font-size:12px}
</style></head><body>
<h1>Vocal Mix AI</h1><p class="sub">Python / FastAPI · ローカル仮サーバー用 MVP 0.1</p>
<div class="panel">
<h2>1. 音源を読み込む</h2>
<p class="hint">WAV / FLAC / AIFF。複数ファイル対応。ファイル名に vocal、main、harm、chorus、inst、instrumental などを含めると初期分類します。</p>
<label>音源ファイル（複数選択可）</label><input id="files" type="file" multiple>
<div id="filelist" class="hint"></div><p class="hint">iPad Safari対応：ファイル選択時の形式フィルターは設定していません。WAV / FLAC / AIFFを選択してください。対応形式はサーバー側で確認します。</p>
</div>
<div class="panel">
<h2>2. MIX方式</h2>
<div class="grid">
<div><label>モード</label><select id="mode"><option value="auto">完全自動MIX</option><option value="assist">半自動MIX（推奨）</option></select></div>
<div><label>出力サンプルレート</label><select id="sr"><option>44100</option><option>48000</option><option>96000</option></select></div>
<div><label>出力形式</label><select id="fmt"><option value="WAV">WAV</option><option value="FLAC">FLAC</option></select></div>
</div>
</div>
<div class="panel">
<h2>3. 処理設定</h2>
<div class="grid">
<div><label>ハイパス（Hz） <b id="hpfv">80</b></label><input id="hpf" type="range" min="20" max="180" value="80"></div>
<div><label>コンプレッション量 <b id="compv">中</b></label><input id="comp" type="range" min="0" max="100" value="45"></div>
<div><label>歯擦音抑制 <b id="deessv">25%</b></label><input id="deess" type="range" min="0" max="100" value="25"></div>
<div><label>リバーブ量 <b id="reverbv">12%</b></label><input id="reverb" type="range" min="0" max="40" value="12"></div>
<div><label>ディレイ量 <b id="delayv">0%</b></label><input id="delay" type="range" min="0" max="30" value="0"></div>
<div><label>目標ピーク <b id="peakv">-1.0 dBFS</b></label><input id="peak" type="range" min="-6" max="-0.3" step="0.1" value="-1"></div>
</div>
<p class="hint">このMVPは解析値とDSP処理を組み合わせる試作です。音楽的な最終判断、ピッチ補正、位相整合、LUFS/True Peak準拠のマスタリングは未実装です。</p>
</div>
<div class="panel">
<h2>4. 解析・MIX</h2>
<button id="run">解析してMIXを書き出す</button>
<div id="status" class="status"></div><div id="results"></div>
</div>
<script>
const $=id=>document.getElementById(id);
const ranges={hpf:['hpfv',v=>v],comp:['compv',v=>v<20?'弱':v<65?'中':'強'],deess:['deessv',v=>v+'%'],reverb:['reverbv',v=>v+'%'],delay:['delayv',v=>v+'%'],peak:['peakv',v=>Number(v).toFixed(1)+' dBFS']};
Object.entries(ranges).forEach(([id,[out,fmt]])=>{$(id).addEventListener('input',()=>$(out).textContent=fmt($(id).value));});
$('files').addEventListener('change',()=>{$('filelist').textContent=[...$('files').files].map(f=>f.name+' ('+(f.size/1048576).toFixed(1)+' MB)').join(' / ');});
$('run').addEventListener('click',async()=>{
 const fs=[...$('files').files]; if(!fs.length){$('status').textContent='音源ファイルを選択してください。';return;}
 const fd=new FormData(); fs.forEach(f=>fd.append('files',f));
 ['mode','sr','fmt','hpf','comp','deess','reverb','delay','peak'].forEach(k=>fd.append(k,$(k).value));
 $('run').disabled=true;$('status').textContent='アップロード・解析・MIX処理中…';$('results').innerHTML='';
 try{
  const r=await fetch('/mix',{method:'POST',body:fd});
  if(!r.ok){const e=await r.json();throw new Error(e.detail||'処理に失敗しました');}
  const blob=await r.blob(), url=URL.createObjectURL(blob), name='vocal_mix_ai_mix.'+($('fmt').value==='FLAC'?'flac':'wav');
  $('status').textContent='MIXを書き出しました。';
  $('results').innerHTML='<p><a href="'+url+'" download="'+name+'">完成音源をダウンロード</a></p>';
  const meta=r.headers.get('X-Mix-Report'); if(meta){const d=JSON.parse(decodeURIComponent(meta));$('results').innerHTML+='<h3>解析レポート</h3><pre>'+JSON.stringify(d,null,2)+'</pre>';}
 }catch(e){$('status').textContent='エラー：'+e.message;}finally{$('run').disabled=false;}
});
</script></body></html>"""

@app.get("/", response_class=HTMLResponse)
def home():
    return HTML

def db(x):
    return 20.0 * np.log10(max(float(x), 1e-12))

def read_audio(file_bytes: bytes):
    try:
        y, sr = sf.read(io.BytesIO(file_bytes), dtype="float32", always_2d=True)
    except Exception as e:
        raise ValueError(f"音声ファイルを読み込めません: {e}")
    if y.shape[0] < 1:
        raise ValueError("音源が空です")
    if not np.isfinite(y).all():
        raise ValueError("NaN/Infを含む音源です")
    return y, int(sr)

def resample(y, old_sr, new_sr):
    if old_sr == new_sr: return y
    g = math.gcd(old_sr, new_sr)
    return signal.resample_poly(y, new_sr//g, old_sr//g, axis=0).astype(np.float32)

def classify(name):
    n = name.lower()
    if any(x in n for x in ["inst","instrumental","karaoke","offvocal","off-vocal","伴奏"]): return "inst"
    if any(x in n for x in ["harm","chorus","back","cho","ハモ","コーラス"]): return "harmony"
    if any(x in n for x in ["double","dbl","ダブル"]): return "double"
    if any(x in n for x in ["vocal","main","lead","歌","vo"]): return "vocal"
    return "other"

def mono_rms(y):
    return float(np.sqrt(np.mean(np.square(y, dtype=np.float64)) + 1e-15))

def analyze(y, sr):
    mono = np.mean(y, axis=1)
    rms = mono_rms(mono)
    peak = float(np.max(np.abs(y)))
    freqs, psd = signal.welch(mono, sr, nperseg=min(8192, len(mono)))
    centroid = float(np.sum(freqs * psd) / max(np.sum(psd), 1e-20)) if len(mono) > 1024 else 0.0
    bands = {}
    for label, lo, hi in [("sub_20_60",20,60),("low_60_250",60,250),("mid_250_2k",250,2000),("presence_2k_6k",2000,6000),("air_6k_16k",6000,16000)]:
        mask=(freqs>=lo)&(freqs<min(hi,sr/2))
        bands[label]=round(float(np.sum(psd[mask])),8)
    return {"duration_sec":round(len(y)/sr,2),"sample_rate":sr,"channels":int(y.shape[1]),
            "rms_dbfs":round(db(rms),2),"peak_dbfs":round(db(peak),2),
            "crest_factor_db":round(db(peak/max(rms,1e-12)),2),
            "spectral_centroid_hz":round(centroid,1),"band_energy":bands}

def butter_filter(y, sr, cutoff, kind):
    cutoff=min(max(cutoff, 10), sr*0.45)
    sos=signal.butter(2, cutoff, btype=kind, fs=sr, output="sos")
    return signal.sosfiltfilt(sos, y, axis=0).astype(np.float32)

def compressor(y, amount):
    if amount <= 0: return y
    # Conservative broadband compressor; threshold and ratio scale with amount.
    threshold = -18.0 + (amount/100.0)*5.0
    ratio = 1.0 + (amount/100.0)*3.0
    eps=1e-9
    mag=np.maximum(np.abs(y),eps)
    level=20*np.log10(mag)
    over=np.maximum(level-threshold,0)
    gain_db=-over*(1.0-1.0/ratio)
    gain=np.power(10.0,gain_db/20.0)
    out=y*gain
    return out.astype(np.float32)

def deesser(y, sr, amount):
    if amount <= 0 or sr < 12000: return y
    hi=butter_filter(y,sr,5500,"highpass")
    # Reduce only the high-frequency component, not the whole signal.
    return (y-hi*(amount/100.0*0.55)).astype(np.float32)

def reverb(y, sr, amount):
    if amount <= 0: return y
    wet=amount/100.0
    out=y.copy()
    # Short, low-level multi-tap room approximation.
    for delay_ms, gain in [(23,0.22),(37,0.16),(53,0.11),(71,0.08)]:
        d=max(1,int(sr*delay_ms/1000))
        if d < len(y): out[d:] += y[:-d]*gain*wet
    return out.astype(np.float32)

def delay_fx(y, sr, amount):
    if amount <= 0: return y
    wet=amount/100.0
    out=y.copy()
    for delay_ms,gain in [(180,0.35),(360,0.18)]:
        d=int(sr*delay_ms/1000)
        if d < len(y): out[d:] += y[:-d]*gain*wet
    return out.astype(np.float32)

def process_track(y, sr, role, settings):
    # Conservative starting balance. These are defaults, not a substitute for listening.
    gains={"inst":0.80,"vocal":1.00,"harmony":0.72,"double":0.68,"other":0.75}
    x=y*gains.get(role,0.75)
    if role in ("vocal","harmony","double"):
        x=butter_filter(x,sr,settings["hpf"],"highpass")
        if role=="vocal":
            x=deesser(x,sr,settings["deess"])
            x=compressor(x,settings["comp"])
            x=reverb(x,sr,settings["reverb"])
            x=delay_fx(x,sr,settings["delay"])
        elif role=="harmony":
            x=compressor(x,settings["comp"]*0.65)
            x=reverb(x,sr,settings["reverb"]*1.25)
        else:
            x=compressor(x,settings["comp"]*0.5)
    return x.astype(np.float32)

@app.post("/mix")
async def mix(
    files: List[UploadFile] = File(...),
    mode: str = Form("assist"),
    sr: int = Form(44100),
    fmt: str = Form("WAV"),
    hpf: float = Form(80),
    comp: float = Form(45),
    deess: float = Form(25),
    reverb_amt: float = Form(12, alias="reverb"),
    delay_amt: float = Form(0, alias="delay"),
    peak_target: float = Form(-1, alias="peak"),
):
    if not files: raise HTTPException(400,"ファイルがありません")
    if sr not in (44100,48000,96000): raise HTTPException(400,"未対応のサンプルレートです")
    if fmt.upper() not in ("WAV","FLAC"): raise HTTPException(400,"出力形式が不正です")
    settings={"hpf":float(hpf),"comp":float(comp),"deess":float(deess),"reverb":float(reverb_amt),"delay":float(delay_amt)}
    tracks=[]; report={"mode":mode,"tracks":[]}
    for f in files:
        ext=Path(f.filename or "").suffix.lower()
        if ext not in ALLOWED: raise HTTPException(400,f"{f.filename}: WAV/FLAC/AIFFのみ対応です")
        data=await f.read()
        if len(data)>MAX_FILE_MB*1024*1024: raise HTTPException(413,f"{f.filename}: 150MBを超えています")
        try: y, old_sr=read_audio(data)
        except ValueError as e: raise HTTPException(400,f"{f.filename}: {e}")
        y=resample(y,old_sr,sr)
        role=classify(f.filename or "")
        report["tracks"].append({"filename":f.filename,"role":role,"analysis":analyze(y,sr)})
        tracks.append((f.filename,role,y))
    max_len=max(len(t[2]) for t in tracks)
    channels=max(t[2].shape[1] for t in tracks)
    mixbuf=np.zeros((max_len,channels),dtype=np.float32)
    for name,role,y in tracks:
        if y.shape[1]==1 and channels==2: y=np.repeat(y,2,axis=1)
        elif y.shape[1]>channels: y=y[:,:channels]
        if y.shape[1]<channels: y=np.pad(y,((0,0),(0,channels-y.shape[1])))
        x=process_track(y,sr,role,settings)
        mixbuf[:len(x)] += x
    peak=float(np.max(np.abs(mixbuf)))
    target=10**(float(peak_target)/20)
    if peak>1e-12: mixbuf *= target/peak
    mixbuf=np.clip(mixbuf,-0.99999,0.99999)
    report["mix_analysis"]=analyze(mixbuf,sr)
    report["notes"]=[
        "ファイル名による自動分類です。誤分類はファイル名を vocal / harmony / double / inst にして再実行してください。",
        "現在の処理は汎用DSPによるMVPで、プロ品質を保証するものではありません。",
        "ピッチ補正、タイミング補正、位相調整、LUFS/True Peak測定、楽曲参照比較は未実装です。",
        "半自動モードは現時点では解析レポートを提示します。パラメータ提案UIは次段階です。"
    ]
    bio=io.BytesIO()
    subtype="PCM_24" if fmt.upper()=="WAV" else "PCM_24"
    sf.write(bio,mixbuf,sr,format=fmt.upper(),subtype=subtype)
    payload=bio.getvalue()
    headers={"X-Mix-Report":__import__("urllib.parse").parse.quote(json.dumps(report,ensure_ascii=False))}
    media="audio/wav" if fmt.upper()=="WAV" else "audio/flac"
    ext="wav" if fmt.upper()=="WAV" else "flac"
    return Response(payload,media_type=media,headers={**headers,"Content-Disposition":f'attachment; filename="vocal_mix_ai_mix.{ext}"'})

@app.get("/health")
def health():
    return {"status":"ok","app":"Vocal Mix AI MVP","version":"0.1.0"}
