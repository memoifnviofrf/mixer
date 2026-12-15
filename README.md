# Vocal Mix AI 1.0

## Features
- Multi-track WAV/FLAC/AIFF input and filename role detection
- Per-track gain, pan, mute/solo, manual pitch shift, timing offset
- HPF and simple low/presence/air tone controls
- Envelope-based compressor and dynamic high-band de-esser
- Reverb/delay send approximation
- Optional key-based pitch snap (librosa.pyin; experimental)
- Integrated LUFS measurement (pyloudnorm)
- 4x oversampled true-peak estimation and conservative global gain cap
- Optional reference track analysis

## Deploy on Render
Build: `pip install -r requirements.txt`
Start: `uvicorn app:app --host 0.0.0.0 --port $PORT`

Use Python 3.12. Upload this folder's contents to the repository root or set the Render root directory to `vocal_mix_ai_cloud`.

## Important limitations
This is a DSP-based assistant, not a trained mixing model. Automatic pitch correction is experimental and uses a median detected offset rather than note-by-note correction. Timing is manually entered; automatic alignment and phase alignment are not implemented. Reference audio is analyzed but not automatically tone-matched. True-peak control is global gain reduction, not a look-ahead limiter. Listen critically and verify exports in a DAW before release.
