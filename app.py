from __future__ import annotations
import io, json, math, os
from pathlib import Path
from typing import List
import numpy as np
import soundfile as sf
from scipy import signal
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import HTMLResponse, Response

app = FastAPI(title="Vocal Mix AI", version="1.0.0")
MAX_FILE_MB = 150
ALLOWED = {".wav", ".flac", ".aiff", ".aif"}

HTML = r"""<!doctype html><html lang="ja"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Vocal Mix AI</title><style>
:root{color-scheme:dark;font-family:system-ui;background:#10131a;color:#edf1f7}
body{max-width:1050px;margin:24px auto;padding:0 16px}h1{font-size:28px}
.panel{background:#191f2b;border:1px solid #30394a;border-radius:12px;padding:16px;margin:14px 0}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px}
label{display:block;font-size:13px;color:#c8d1df;margin:7px 0}
input,select,button{font:inherit}input[type=file],select,input[type=number]{width:100%;box-sizing:border-box;padding:9px;background:#101722;border:1px solid #39465b;border-radius:7px;color:white}
input[type=range]{width:100%}button{background:#8da9ff;color:#10131a;font-weight:700;border:0;border-radius:8px;padding:12px 18px}
button:disabled{opacity:.5}.hint{font-size:12px;color:#9eabc0}.status{white-space:pre-wrap;color:#b9d2ff}
.track{border-top:1px solid #30394a;padding:10px 0}.trackgrid{display:grid;grid-template-columns:2fr repeat(5,minmax(70px,1fr));gap:8px;align-items:center}
.trackgrid input{min-width:0}.trackgrid label{margin:0}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}
@media(max-width:650px){.trackgrid{grid-template-columns:1fr 1fr}.trackname{grid-column:1/-1}}
</style></head><body>
<h1>Vocal Mix AI 1.0</h1><p class="hint">マルチトラック解析・DSPミックス試作。音源は処理後に保存されません。</p>
<div class="panel"><h2>1. 音源</h2>
<label>トラック（WAV / FLAC / AIFF、複数選択）</label><input id="files" type="file" multiple>
<div id="filelist" class="hint"></div>
<label>リファレンス音源（任意・比較用）</label><input id="reference" type="file" accept="audio/*,.wav,.flac,.aiff,.aif">
<div class="hint">iPad Safariの選択制限を避けるため形式フィルターを外しています。対応形式はサーバー側で検証します。</div>
<div id="tracks"></div></div>
<div class="panel"><h2>2. モードと出力</h2><div class="grid">
<div><label>MIXモード</label><select id="mode"><option value="auto">自動設定</option><option value="assist">手動設定＋推奨値</option></select></div>
<div><label>サンプルレート</label><select id="sr"><option>44100</option><option selected>48000</option><option>96000</option></select></div>
<div><label>形式</label><select id="fmt"><option>WAV</option><option>FLAC</option></select></div>
<div><label>目標ラウドネス（LUFS）</label><input id="lufs" type="number" min="-24" max="-9" step="0.5" value="-14"></div>
<div><label>True Peak上限（dBTP）</label><input id="tp" type="number" min="-3" max="-0.3" step="0.1" value="-1"></div>
</div></div>
<div class="panel"><h2>3. 全体処理</h2><div class="grid">
<div><label>HPF Hz</label><input id="hpf" type="number" min="20" max="300" value="75"></div>
<div><label>低域カット/補正 dB（120Hz）</label><input id="loweq" type="number" min="-12" max="12" step=".5" value="0"></div>
<div><label>プレゼンス dB（3.5kHz）</label><input id="pres" type="number" min="-12" max="12" step=".5" value="1"></div>
<div><label>エアー dB（10kHz）</label><input id="air" type="number" min="-12" max="12" step=".5" value="0"></div>
<div><label>コンプレッサー量 0–100</label><input id="comp" type="number" min="0" max="100" value="40"></div>
<div><label>アタック ms</label><input id="attack" type="number" min="1" max="100" value="10"></div>
<div><label>リリース ms</label><input id="release" type="number" min="10" max="500" value="100"></div>
<div><label>ディエッサー量 0–100</label><input id="deess" type="number" min="0" max="100" value="20"></div>
<div><label>リバーブ量 0–40</label><input id="reverb" type="number" min="0" max="40" value="10"></div>
<div><label>ディレイ量 0–30</label><input id="delay" type="number" min="0" max="30" value="0"></div>
<div><label>ピッチ補正強度 0–100</label><input id="pitch" type="number" min="0" max="100" value="0"></div>
<div><label>補正キー</label><select id="key"><option value="">指定なし（補正しない）</option>
<option>C</option><option>C#</option><option>D</option><option>D#</option><option>E</option><option>F</option><option>F#</option><option>G</option><option>G#</option><option>A</option><option>A#</option><option>B</option></select></div>
</div><p class="hint">ピッチ補正は指定キーへの簡易スナップ処理です。自動キー推定・音符単位の編集ではありません。</p></div>
<div class="panel"><h2>4. 実行</h2><button id="run">解析してMIX</button><p id="status" class="status"></p><div id="result"></div></div>
<script>
const $=id=>document.getElementById(id);let trackFiles=[];
function role(name){let n=name.toLowerCase();if(/inst|instrumental|karaoke|off.?vocal|伴奏/.test(n))return'inst';if(/harm|chorus|back|cho|ハモ|コーラス/.test(n))return'harmony';if(/double|dbl|ダブル/.test(n))return'double';if(/vocal|main|lead|歌|vo/.test(n))return'vocal';return'other'}
$('files').onchange=()=>{
 trackFiles=[...$('files').files];$('filelist').textContent=trackFiles.map(f=>f.name+' ('+(f.size/1048576).toFixed(1)+'MB)').join(' / ');
 $('tracks').innerHTML=trackFiles.map((f,i)=>`<div class="track"><div class="trackgrid">
 <div class="trackname"><b>${f.name.replace(/[&<>"']/g,'')}</b><div class="hint">${role(f.name)}</div></div>
 <label>Gain dB<input type="number" id="g${i}" value="${role(f.name)==='inst'?-2:0}" min="-36" max="12" step=".5"></label>
 <label>Pan<input type="number" id="p${i}" value="0" min="-100" max="100"></label>
 <label>Pitch st<input type="number" id="s${i}" value="0" min="-12" max="12" step=".1"></label>
 <label>Timing ms<input type="number" id="t${i}" value="0" min="-500" max="500"></label>
 <label>Mute<input type="checkbox" id="m${i}"></label><label>Solo<input type="checkbox" id="o${i}"></label>
 </div></div>`).join('');
};
$('run').onclick=async()=>{
 if(!trackFiles.length){$('status').textContent='音源を選択してください';return}
 let configs=trackFiles.map((f,i)=>({gain_db:+$('g'+i).value,pan:+$('p'+i).value,pitch_semitones:+$('s'+i).value,timing_ms:+$('t'+i).value,mute:$('m'+i).checked,solo:$('o'+i).checked}));
 let fd=new FormData();trackFiles.forEach(f=>fd.append('files',f));
 if($('reference').files[0])fd.append('reference',$('reference').files[0]);
 fd.append('track_config',JSON.stringify(configs));
 ['mode','sr','fmt','lufs','tp','hpf','loweq','pres','air','comp','attack','release','deess','reverb','delay','pitch','key'].forEach(k=>fd.append(k,$(k).value));
 $('run').disabled=true;$('status').textContent='アップロード・解析・処理中…';$('result').innerHTML='';
 try{let r=await fetch('/mix',{method:'POST',body:fd});if(!r.ok){let e=await r.json();throw Error(e.detail||'処理失敗')}
 let blob=await r.blob(),url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download='vocal_mix_ai_master.'+($('fmt').value==='FLAC'?'flac':'wav');a.textContent='完成音源をダウンロード';$('result').append(a);
 let rep=r.headers.get('X-Mix-Report');if(rep){let pre=document.createElement('pre');pre.textContent=JSON.stringify(JSON.parse(decodeURIComponent(rep)),null,2);$('result').append(pre)}
 $('status').textContent='完了';}catch(e){$('status').textContent='エラー：'+e.message}finally{$('run').disabled=false}
};
</script></body></html>"""

def db(x): return 20.0 * np.log10(max(float(x), 1e-12))
def read_audio(data):
    try: y,sr=sf.read(io.BytesIO(data),dtype="float32",always_2d=True)
    except Exception as e: raise ValueError(f"音源を読み込めません: {e}")
    if len(y)==0 or not np.isfinite(y).all(): raise ValueError("空または不正な音源です")
    return y,int(sr)
def resample(y,a,b):
    if a==b:return y
    g=math.gcd(a,b);return signal.resample_poly(y,b//g,a//g,axis=0).astype(np.float32)
def classify(name):
    n=name.lower()
    if any(s in n for s in ("inst","instrumental","karaoke","offvocal","off-vocal","伴奏")):return "inst"
    if any(s in n for s in ("harm","chorus","back","cho","ハモ","コーラス")):return "harmony"
    if any(s in n for s in ("double","dbl","ダブル")):return "double"
    if any(s in n for s in ("vocal","main","lead","歌","vo")):return "vocal"
    return "other"
def analyze(y,sr):
    mono=np.mean(y,axis=1);rms=float(np.sqrt(np.mean(y.astype(np.float64)**2)+1e-15));peak=float(np.max(np.abs(y)))
    nper=min(8192,max(256,2**int(np.floor(np.log2(max(256,len(mono)))))))
    f,p=signal.welch(mono,sr,nperseg=nper);total=float(np.sum(p))+1e-20
    bands={};fractions={}
    for name,lo,hi in [("sub_20_60",20,60),("low_60_250",60,250),("mid_250_2k",250,2000),("presence_2k_6k",2000,6000),("air_6k_16k",6000,16000)]:
        mask=(f>=lo)&(f<min(hi,sr/2));v=float(np.sum(p[mask]));bands[name]=round(v,10);fractions[name]=round(v/total,5)
    return {"duration_sec":round(len(y)/sr,2),"sample_rate":sr,"channels":y.shape[1],"rms_dbfs":round(db(rms),2),
      "peak_dbfs":round(db(peak),2),"crest_factor_db":round(db(peak/max(rms,1e-12)),2),
      "spectral_centroid_hz":round(float(np.sum(f*p)/total),1),"band_energy":bands,"band_fraction":fractions}
def filt(y,sr,cut,kind,order=2):
    cut=min(max(float(cut),10),sr*.45);sos=signal.butter(order,cut,btype=kind,fs=sr,output="sos")
    return signal.sosfiltfilt(sos,y,axis=0).astype(np.float32)
def peak_env(x,sr,attack,release):
    aa=math.exp(-1/max(1,sr*attack/1000));rr=math.exp(-1/max(1,sr*release/1000))
    env=np.empty_like(x,dtype=np.float32);state=np.zeros(x.shape[1],np.float32)
    for i,v in enumerate(np.abs(x)):
        c=np.where(v>state,aa,rr);state=c*state+(1-c)*v;env[i]=state
    return env
def compressor(y,sr,amount,attack,release):
    if amount<=0:return y
    det=np.max(np.abs(y),axis=1,keepdims=True);env=peak_env(det,sr,attack,release)
    level=20*np.log10(np.maximum(env,1e-8));th=-20+5*amount/100;ratio=1+3*amount/100;knee=6
    over=level-th;half=knee/2
    red=np.where(over<=-half,0,np.where(over>=half,over*(1-1/ratio),((over+half)**2)/(2*knee)*(1-1/ratio)))
    return (y*np.power(10,-red/20)).astype(np.float32)
def eq(y,sr,low_db,pres_db,air_db):
    x=y
    # Peaking EQ at 3.5 kHz and low shelf / high shelf biquads.
    if abs(low_db)>.01:
        sos=signal.butter(2,180,btype="low",fs=sr,output="sos")
        low=signal.sosfilt(sos,x,axis=0);x=x+low*(10**(low_db/20)-1)
    if abs(pres_db)>.01:
        b,a=signal.iirpeak(3500,Q=1.0,fs=sr)
        band=signal.lfilter(b,a,x,axis=0)
        x=x+band*(10**(pres_db/20)-1)
    if abs(air_db)>.01:
        hi=filt(x,sr,min(9000,sr*.4),"highpass");x=x+hi*(10**(air_db/20)-1)
    return x.astype(np.float32)
def deesser(y,sr,amount):
    if amount<=0:return y
    hi=filt(y,sr,min(5200,sr*.4),"highpass");env=peak_env(np.max(np.abs(hi),axis=1,keepdims=True),sr,2,45)
    threshold=max(float(np.percentile(env,75))*1.25,1e-5);reduction=np.clip((env-threshold)/np.maximum(env,1e-8)*amount/100*.65,0,.55)
    return (y-hi*reduction).astype(np.float32)
def shift_pitch(y,sr,semitones):
    if abs(semitones)<.01:return y
    try:
        import librosa
        channels=[librosa.effects.pitch_shift(y[:,i].astype(np.float32),sr=sr,n_steps=float(semitones)) for i in range(y.shape[1])]
        n=min(map(len,channels));return np.stack([c[:n] for c in channels],axis=1).astype(np.float32)
    except Exception as e: raise ValueError(f"ピッチシフト処理に失敗しました（librosa）: {e}")
def snap_to_key(y,sr,key,strength):
    if not key or strength<=0:return y,{"enabled":False}
    try:
        import librosa
        names=['C','C#','D','D#','E','F','F#','G','G#','A','A#','B'];root=names.index(key)
        out=[]
        for c in range(y.shape[1]):
            f0,voiced,prob=librosa.pyin(y[:,c],fmin=librosa.note_to_hz('C2'),fmax=librosa.note_to_hz('C7'),sr=sr,frame_length=2048,hop_length=256)
            shifts=np.zeros_like(f0)
            for i,hz in enumerate(f0):
                if hz and np.isfinite(hz) and voiced[i]:
                    midi=librosa.hz_to_midi(hz); candidates=np.arange(math.floor(midi)-1,math.ceil(midi)+2)
                    valid=[n for n in candidates if int(round(n))%12 in [(root+x)%12 for x in [0,2,4,5,7,9,11]]]
                    target=min(valid,key=lambda n:abs(n-midi));shifts[i]=(target-midi)*strength/100
            # interpolate frame shifts to sample positions and phase-vocoder shift in short frames
            shift_samples=np.interp(np.arange(len(y)),np.arange(len(shifts))*256,shifts,left=0,right=0)
            # Global mean is intentionally not applied: avoid unstable sample-wise resampling.
            mean_shift=float(np.median(shift_samples[np.abs(shift_samples)>.01])) if np.any(np.abs(shift_samples)>.01) else 0
            out.append(librosa.effects.pitch_shift(y[:,c].astype(np.float32),sr=sr,n_steps=mean_shift))
        n=min(map(len,out));return np.stack([c[:n] for c in out],axis=1),{"enabled":True,"method":"median detected pitch offset to nearest major-scale note","limitation":"not note-by-note transparent correction"}
    except Exception as e: raise ValueError(f"キー補正に失敗しました: {e}")
def align_to_reference(y,ref,max_ms,sr):
    if max_ms<=0 or len(y)<10 or len(ref)<10:return y,0
    # Cross-correlate downsampled mono signals; limit search window.
    a=np.mean(y,axis=1);b=np.mean(ref,axis=1);step=max(1,sr//4000)
    a=a[::step];b=b[::step];limit=int(max_ms*sr/1000/step)
    corr=signal.correlate(a,b,mode="full",method="fft");lags=signal.correlation_lags(len(a),len(b),mode="full")
    mask=np.abs(lags)<=limit
    lag=int(lags[mask][np.argmax(np.abs(corr[mask]))])*step
    if lag>0:return y[lag:],lag
    if lag<0:return np.pad(y,((-lag,0),(0,0))),lag
    return y,0
def pan_stereo(y,pan):
    pan=float(np.clip(pan,-100,100))/100
    if y.shape[1]==1:y=np.repeat(y,2,axis=1)
    if y.shape[1]>=2:
        l=math.sqrt((1-pan)/2)*math.sqrt(2);r=math.sqrt((1+pan)/2)*math.sqrt(2)
        y=y.copy();y[:,0]*=l;y[:,1]*=r
    return y
def add_fx(y,sr,rv,dl):
    x=y.copy()
    for ms,g in [(29,.22),(43,.16),(61,.11),(79,.08)]:
        d=int(sr*ms/1000)
        if d<len(y):x[d:]+=y[:-d]*g*rv/100
    for ms,g in [(190,.35),(380,.18)]:
        d=int(sr*ms/1000)
        if d<len(y):x[d:]+=y[:-d]*g*dl/100
    return x
def true_peak(y):
    up=signal.resample_poly(y,4,1,axis=0)
    return float(np.max(np.abs(up)))
def true_peak_limit(y,sr,limit_db):
    target=10**(limit_db/20);tp=true_peak(y)
    if tp<=target:return y,db(tp)
    # Conservative global gain reduction; no lookahead brickwall limiting artifacts.
    gain=target/tp
    return (y*gain).astype(np.float32),db(true_peak(y*gain))
def loudness(y,sr):
    try:
        import pyloudnorm as pyln
        return float(pyln.Meter(sr).integrated_loudness(y))
    except Exception:return None
def loudness_normalize(y,sr,target_lufs,tp_limit):
    before=loudness(y,sr)
    gain_db=0 if before is None or not np.isfinite(before) else float(target_lufs-before)
    x=y*(10**(gain_db/20))
    x,tp=true_peak_limit(x,sr,tp_limit)
    after=loudness(x,sr)
    return x,{"integrated_lufs_before":None if before is None else round(before,2),
      "integrated_lufs_after":None if after is None else round(after,2),"true_peak_dbtp_after":round(tp,2),
      "requested_lufs":target_lufs,"tp_limit_dbtp":tp_limit}
def align_double_track(y, lead, sr, max_ms=50):
    """Align a double to the lead by cross-correlation and correct polarity when strongly negative."""
    if lead is None or len(y)<32 or len(lead)<32:
        return y, {"alignment_ms": 0.0, "polarity_inverted": False}
    n=min(len(y),len(lead),sr*20)
    a=np.mean(y[:n],axis=1); b=np.mean(lead[:n],axis=1)
    step=max(1,sr//4000); a=a[::step]; b=b[::step]
    corr=signal.correlate(a,b,mode="full",method="fft")
    lags=signal.correlation_lags(len(a),len(b),mode="full")
    lim=int(max_ms*sr/1000/step); mask=np.abs(lags)<=lim
    idx=np.flatnonzero(mask)[np.argmax(np.abs(corr[mask]))]
    lag=int(lags[idx])*step
    if lag>0: y=y[lag:]
    elif lag<0: y=np.pad(y,((-lag,0),(0,0)))
    # Polarity is judged only after lag alignment and only for the shared overlap.
    m=min(len(y),len(lead))
    polarity=False
    if m>32:
        aa=np.mean(y[:m],axis=1);bb=np.mean(lead[:m],axis=1)
        denom=np.linalg.norm(aa)*np.linalg.norm(bb)+1e-12
        c=float(np.dot(aa,bb)/denom)
        if c < -0.25:
            y=-y;polarity=True
    return y, {"alignment_ms": round(lag*1000/sr,2), "polarity_inverted": polarity}

def recommendations(analysis):
    if not analysis:return {"hpf":75,"comp":40,"deess":20,"loweq":0,"pres":1,"air":0},["vocal分類なし：標準値"]
    f=analysis["band_fraction"];rec={"hpf":75,"comp":40,"deess":20,"loweq":0,"pres":1,"air":0};notes=[]
    if f["low_60_250"]>.45:rec["hpf"]=95;rec["loweq"]=-1;notes.append("低域比率が高め：HPF/低域整理を控えめに提案")
    if f["presence_2k_6k"]<.06:notes.append("プレゼンス比率が低め：存在感を聴感確認。自動ブーストは行いません")
    if analysis["crest_factor_db"]>18:rec["comp"]=55;notes.append("ピークと平均の差が大きい：圧縮を少し強めに提案")
    return rec,notes or ["解析値から標準的な初期値を提案"]
@app.get("/",response_class=HTMLResponse)
def home():return HTML
@app.get("/health")
def health():return {"status":"ok","app":"Vocal Mix AI","version":"1.0.0"}
@app.post("/mix")
async def mix(files:List[UploadFile]=File(...),reference:UploadFile|None=File(None),
 mode:str=Form("assist"),sr:int=Form(48000),fmt:str=Form("WAV"),track_config:str=Form("[]"),
 lufs:float=Form(-14),tp:float=Form(-1),hpf:float=Form(75),loweq:float=Form(0),pres:float=Form(1),air:float=Form(0),
 comp:float=Form(40),attack:float=Form(10),release:float=Form(100),deess:float=Form(20),reverb:float=Form(10),delay:float=Form(0),
 pitch:float=Form(0),key:str=Form("")):
    if not files:raise HTTPException(400,"音源がありません")
    if sr not in (44100,48000,96000) or fmt.upper() not in ("WAV","FLAC"):raise HTTPException(400,"出力設定が不正です")
    if not (-24<=lufs<=-9 and -3<=tp<=-.3):raise HTTPException(400,"ラウドネス/True Peak設定範囲外")
    try:configs=json.loads(track_config)
    except:raise HTTPException(400,"トラック設定JSONが不正です")
    if len(configs)!=len(files):raise HTTPException(400,"トラック設定数が一致しません")
    loaded=[];report={"mode":mode,"tracks":[]}
    ref_y=None
    if reference:
        ext=Path(reference.filename or "").suffix.lower()
        if ext not in ALLOWED:raise HTTPException(400,"リファレンスはWAV/FLAC/AIFFのみ")
        raw=await reference.read()
        if len(raw)>MAX_FILE_MB*1024*1024:raise HTTPException(413,"リファレンスが150MBを超えています")
        try:ref_y,ref_sr=read_audio(raw);ref_y=resample(ref_y,ref_sr,sr)
        except ValueError as e:raise HTTPException(400,str(e))
        report["reference_analysis"]=analyze(ref_y,sr)
    for i,f in enumerate(files):
        ext=Path(f.filename or "").suffix.lower()
        if ext not in ALLOWED:raise HTTPException(400,f"{f.filename}: WAV/FLAC/AIFFのみ対応")
        raw=await f.read()
        if len(raw)>MAX_FILE_MB*1024*1024:raise HTTPException(413,f"{f.filename}: 150MB超過")
        try:y,old=read_audio(raw);y=resample(y,old,sr)
        except ValueError as e:raise HTTPException(400,f"{f.filename}: {e}")
        role=classify(f.filename or "");cfg=configs[i]
        report["tracks"].append({"filename":f.filename,"role":role,"analysis":analyze(y,sr)})
        loaded.append((f.filename,role,y,cfg))
    vocal=next((x[2] for x in loaded if x[1]=="vocal"),None)
    rec,notes=recommendations(next((t["analysis"] for t in report["tracks"] if t["role"]=="vocal"),None))
    settings={"hpf":hpf,"loweq":loweq,"pres":pres,"air":air,"comp":comp,"attack":attack,"release":release,"deess":deess,"reverb":reverb,"delay":delay}
    if mode=="auto":settings.update(rec)
    report["recommended_settings"]=rec;report["recommendation_notes"]=notes;report["settings_applied"]=settings
    if ref_y is not None:report["reference_comparison"]={"reference":report["reference_analysis"],"mix_comparison":"Compare integrated LUFS and band fractions in this report; no automatic tonal matching is applied."}
    solo_any=any(bool(c.get("solo")) for *_,c in loaded)
    lead_audio=next((t[2] for t in loaded if t[1]=="vocal"),None)
    processed=[];maxlen=0
    for name,role,y,cfg in loaded:
        if cfg.get("mute") or (solo_any and not cfg.get("solo")):continue
        if role == "double" and lead_audio is not None:
            y, align_report = align_double_track(y, lead_audio, sr)
            report.setdefault("double_alignment", []).append({"track": name, **align_report})
        if role in ("vocal","harmony","double"):
            y=filt(y,sr,settings["hpf"],"highpass")
        y=eq(y,sr,settings["loweq"],settings["pres"],settings["air"])
        if role=="vocal":
            y=deesser(y,sr,settings["deess"]);y=compressor(y,sr,settings["comp"],settings["attack"],settings["release"])
            if key and pitch>0:y,pr=snap_to_key(y,sr,key,pitch);report.setdefault("pitch_correction",[]).append({"track":name,**pr})
        if abs(float(cfg.get("pitch_semitones",0)))>.01:y=shift_pitch(y,sr,float(cfg["pitch_semitones"]))
        offset=int(float(cfg.get("timing_ms",0))*sr/1000)
        if offset>0:y=np.pad(y,((offset,0),(0,0)))
        elif offset<0:y=y[min(-offset,len(y)):]
        if role=="vocal":y=add_fx(y,sr,settings["reverb"],settings["delay"])
        gain=10**(float(cfg.get("gain_db",0))/20);y=y*gain
        y=pan_stereo(y,float(cfg.get("pan",0)))
        processed.append((name,y));maxlen=max(maxlen,len(y))
    if not processed:raise HTTPException(400,"Mute/Solo設定により有効なトラックがありません")
    mixbuf=np.zeros((maxlen,2),np.float32)
    for _,y in processed:mixbuf[:len(y)]+=y
    pre=analyze(mixbuf,sr)
    mixbuf,master=loudness_normalize(mixbuf,sr,lufs,tp)
    report["mix_analysis_before_master"]=pre;report["mastering"]=master;report["mix_analysis_after_master"]=analyze(mixbuf,sr)
    report["limitations"]=[
      "キー補正はlibrosa.pyinで推定した中央値オフセットによる簡易補正で、音符単位のピッチ編集ではありません。",
      "トラックの手動ピッチシフトはlibrosa.effects.pitch_shiftを使用します。",
      "タイミングはミリ秒単位の手動オフセットです。自動アラインメントは未実装です。",
      "ダブルトラックのみ、リードとの相互相関で最大±50msの位置合わせと極性判定を試みます。異なる歌唱内容のハモリには適用しません。",
      "True Peakは4倍オーバーサンプリング測定後の全体ゲイン制御です。ブリックウォール・リミッターではありません。",
      "LUFSはpyloudnormによる統合ラウドネス測定です。目標LUFSとTP制限が両立しない場合TP制限を優先します。",
      "リファレンスは解析比較用です。自動マッチEQ/ラウドネス転写は未実装です。",
      "本ソフトはDSPベースの制作補助であり、プロ品質や音楽的判断を保証しません。必ず耳で確認してください。"
    ]
    bio=io.BytesIO();sf.write(bio,mixbuf,sr,format=fmt.upper(),subtype="PCM_24")
    from urllib.parse import quote
    headers={"X-Mix-Report":quote(json.dumps(report,ensure_ascii=False))}
    return Response(bio.getvalue(),media_type="audio/wav" if fmt.upper()=="WAV" else "audio/flac",
      headers={**headers,"Content-Disposition":f'attachment; filename="vocal_mix_ai_master.{fmt.lower()}"'})
