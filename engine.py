"""Bilingual Chatterbox inference, script tags, and audio assembly."""
from __future__ import annotations
import os, re, shutil, subprocess, sys, tempfile, threading, gc
from dataclasses import dataclass
from pathlib import Path
from math import gcd
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

BN_MODEL_ID = "BosonLab/chatterbox-bangla"
TOOLKIT_URL = "https://github.com/gokhaneraslan/chatterbox-finetuning.git"
MAX_CHARS, TARGET_SR = 220, 24000
_MODEL_CACHE = {}
_LOCK = threading.RLock()
_TOOLKIT = Path(os.getenv("CHATTERBOX_TOOLKIT_DIR", "/tmp/chatterbox-finetuning"))

@dataclass
class Segment:
    text: str
    emotion: str = "normal"
    language: str | None = None
    pause_after: float = 0.0

def split_long_text(text: str, limit: int = MAX_CHARS) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    chunks = []
    while len(text) > limit:
        cut = max(text.rfind(mark, 0, limit + 1) for mark in ("।", ".", "!", "?", ";", ",", " "))
        if cut < limit // 3: cut = limit
        else: cut += 1
        chunks.append(text[:cut].strip())
        text = text[cut:].strip()
    if text: chunks.append(text)
    return [x for x in chunks if x]

def parse_script(script: str, language_mode: str = "Auto-detect") -> list[Segment]:
    token_re = re.compile(r"(\[(?:normal|sad|excited|serious|bn|en|pause\s*=\s*\d+(?:\.\d+)?s)\])", re.I)
    emotion, lang = "normal", {"বাংলা":"bn", "English":"en"}.get(language_mode)
    segments = []
    for part in token_re.split(script or ""):
        low = part.strip().lower()
        if not part.strip(): continue
        if low in ("[normal]", "[sad]", "[excited]", "[serious]"):
            emotion = low[1:-1]; continue
        if low == "[bn]": lang = "bn"; continue
        if low == "[en]": lang = "en"; continue
        if low.startswith("[pause="):
            seconds = float(re.search(r"([\d.]+)", low).group(1))
            if segments: segments[-1].pause_after = min(5.0, max(0.0, seconds))
            else: segments.append(Segment("", emotion, lang, min(5.0, max(0.0, seconds))))
            continue
        detected = lang or ("bn" if re.search(r"[\u0980-\u09FF]", part) else "en")
        segments.extend(Segment(chunk, emotion, detected) for chunk in split_long_text(part))
    return [s for s in segments if s.text or s.pause_after]

def _ensure_toolkit():
    if not (_TOOLKIT / "src" / "chatterbox_").exists():
        shutil.rmtree(_TOOLKIT, ignore_errors=True)
        subprocess.run(["git","clone","--depth","1",TOOLKIT_URL,str(_TOOLKIT)],check=True,capture_output=True,text=True,timeout=180)
    f = _TOOLKIT / "src" / "chatterbox_" / "tts.py"
    src = f.read_text(encoding="utf-8")
    old = '        t3 = T3()\n        t3_state = load_file(ckpt_dir / "t3_cfg.safetensors")'
    new = ('        t3_state = load_file(ckpt_dir / "t3_cfg.safetensors")\n'
           '        from .models.t3.modules.t3_config import T3Config\n'
           '        t3 = T3(hp=T3Config(text_tokens_dict_size=t3_state["text_emb.weight"].shape[0]))')
    if old in src: f.write_text(src.replace(old,new),encoding="utf-8")
    elif 'T3Config(text_tokens_dict_size=t3_state["text_emb.weight"].shape[0])' not in src:
        raise RuntimeError("Could not safely apply the Bengali vocabulary-size compatibility patch.")
    if str(_TOOLKIT) not in sys.path: sys.path.insert(0,str(_TOOLKIT))
    return _TOOLKIT

def _device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"

def _load_model(language):
    import torch
    from huggingface_hub import snapshot_download
    with _LOCK:
        if language in _MODEL_CACHE: return _MODEL_CACHE[language]
        # Keep only one large model on the GPU; bilingual alternation may reload cached weights.
        if _MODEL_CACHE:
            _MODEL_CACHE.clear()
            gc.collect()
            if torch.cuda.is_available(): torch.cuda.empty_cache()
        device = _device()
        if language == "bn":
            _ensure_toolkit()
            from src.chatterbox_.tts import ChatterboxTTS
            model = ChatterboxTTS.from_local(snapshot_download(repo_id=BN_MODEL_ID),device=device)
        else:
            from chatterbox.tts import ChatterboxTTS
            model = ChatterboxTTS.from_pretrained(device=device)
        _MODEL_CACHE[language] = model
        return model

def _reference(path):
    if not path: return None
    if not os.path.isfile(path): raise ValueError("A selected voice sample could not be read.")
    probe = subprocess.run(["ffprobe","-v","error","-show_entries","format=duration","-of","default=noprint_wrappers=1:nokey=1",path],capture_output=True,text=True)
    if probe.returncode == 0 and probe.stdout.strip():
        duration = float(probe.stdout.strip())
        if duration < 3 or duration > 30: raise ValueError("Voice samples must be 3–30 seconds; 5–15 seconds is recommended.")
    return path

def _synthesize(text, language, reference, exaggeration, cfg_weight):
    import torch
    model = _load_model(language)
    try: audio = model.generate(text,audio_prompt_path=reference,exaggeration=exaggeration,cfg_weight=cfg_weight)
    except TypeError: audio = model.generate(text,audio_prompt_path=reference)
    arr = audio.detach().float().cpu().numpy() if isinstance(audio,torch.Tensor) else np.asarray(audio,dtype=np.float32)
    return np.squeeze(arr).astype(np.float32), int(getattr(model,"sr",TARGET_SR))

def _resample(audio, sr):
    if sr == TARGET_SR: return audio
    d = gcd(sr,TARGET_SR)
    return resample_poly(audio,TARGET_SR//d,sr//d).astype(np.float32)

def synthesize_documentary(script, normal_ref, sad_ref=None, excited_ref=None, serious_ref=None,
                           language_mode="Auto-detect", exaggeration=0.5, cfg_weight=0.5, progress=None):
    refs = {"normal":_reference(normal_ref),"sad":_reference(sad_ref),
            "excited":_reference(excited_ref),"serious":_reference(serious_ref)}
    if not script or not script.strip(): raise ValueError("Please enter a documentary script first.")
    segments = parse_script(script,language_mode)
    if not segments: raise ValueError("No speech text found. Check your script and tags.")
    total = max(1,sum(bool(s.text) for s in segments)); done = 0; parts = []
    for seg in segments:
        if seg.text:
            ref = refs.get(seg.emotion) or refs["normal"]
            boost = {"normal":0.0,"sad":0.12,"excited":0.22,"serious":0.08}[seg.emotion]
            wav,sr = _synthesize(seg.text,seg.language or "en",ref,min(1,max(0,float(exaggeration)+boost)),float(cfg_weight))
            parts.append(_resample(wav.reshape(-1),sr)); done += 1
            if progress: progress(done/total,desc=f"Generating narration {done}/{total}")
        if seg.pause_after: parts.append(np.zeros(int(TARGET_SR*seg.pause_after),dtype=np.float32))
    if not parts: raise RuntimeError("The models returned no audio.")
    merged = np.concatenate(parts)
    peak = float(np.max(np.abs(merged))) if merged.size else 0
    if peak: merged *= min(1.0,0.89/peak)
    folder = tempfile.mkdtemp(prefix="doc-voice-")
    wav_path,mp3_path = str(Path(folder)/"documentary_voiceover.wav"),str(Path(folder)/"documentary_voiceover.mp3")
    sf.write(wav_path,merged,TARGET_SR,subtype="PCM_16")
    result = subprocess.run(["ffmpeg","-y","-loglevel","error","-i",wav_path,"-codec:a","libmp3lame","-b:a","192k",mp3_path],capture_output=True,text=True)
    if result.returncode: raise RuntimeError("WAV is ready, but MP3 conversion failed. Check ffmpeg.")
    return wav_path,mp3_path
