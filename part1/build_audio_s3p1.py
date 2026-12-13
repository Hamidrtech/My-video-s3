#!/usr/bin/env python3
"""
Assemble cinema-grade Season 3 Part 1 ("تونلِ خاموش") audio master:
- Uses all 14 verified clean TTS chunks (with trimmed first takes for 02r, 03, 04 and regenerated 14)
- Concrete-corridor PA/intercom filter + echo on s3p1-02r
- 0.85s dramatic dead-silence drop after Cold Open PA warning
- Continuous filtered mountain wind ambience + sub-bass tension drone
- Real human heartbeat (heartbeat.ogg) during tunnel stealth clearance
- Sharp metallic clang + tension swell during tunnel escape
- Closing J-Cut heavy gate hum ready to bridge seamlessly into Part 2
- Normalized to -16 LUFS, 48kHz, 192k MP3 + Whisper sentence timeline saved to s3_movie/part1/asr_final.json
"""

import os
import json
import subprocess
import numpy as np
from faster_whisper import WhisperModel

SR = 48000
BASE = "s3_movie/part1"
WORK = f"{BASE}/audio_work"
OUT_MP3 = "/working_dir/c_897fb9dda246716b/artifacts/file_generation/ttl=63d/output/S3P1-Audio-FINAL.mp3"
os.makedirs(WORK, exist_ok=True)
os.makedirs(os.path.dirname(OUT_MP3), exist_ok=True)

CHUNKS = [
    ("s3p1-01",  f"{BASE}/tts_audio/s3p1-01.mp3",        1.00, 0.35),
    ("s3p1-02r", f"{BASE}/tts_audio/s3p1-02r_clean.mp3", 1.00, 0.85),  # 0.85s DEAD SILENCE after PA warning!
    ("s3p1-03",  f"{BASE}/tts_audio/s3p1-03_clean.mp3",  1.00, 0.45),
    ("s3p1-04",  f"{BASE}/tts_audio/s3p1-04_clean.mp3",  1.00, 0.35),
    ("s3p1-05",  f"{BASE}/tts_audio/s3p1-05.mp3",        1.00, 0.45),
    ("s3p1-06",  f"{BASE}/tts_audio/s3p1-06.mp3",        1.00, 0.35),
    ("s3p1-07",  f"{BASE}/tts_audio/s3p1-07.mp3",        1.01, 0.45),
    ("s3p1-08",  f"{BASE}/tts_audio/s3p1-08.mp3",        1.00, 0.35),
    ("s3p1-09",  f"{BASE}/tts_audio/s3p1-09.mp3",        1.00, 0.45),
    ("s3p1-10",  f"{BASE}/tts_audio/s3p1-10.mp3",        1.01, 0.30),
    ("s3p1-11",  f"{BASE}/tts_audio/s3p1-11.mp3",        1.02, 0.25),
    ("s3p1-12",  f"{BASE}/tts_audio/s3p1-12.mp3",        1.04, 0.50),
    ("s3p1-13",  f"{BASE}/tts_audio/s3p1-13.mp3",        1.00, 0.65),
    ("s3p1-14",  f"{BASE}/tts_audio/s3p1-14_clean.mp3",  0.98, 1.80),  # 1.8s tail for J-Cut gate hum into Part 2
]


def load_pcm(path, af=None):
    cmd = ["ffmpeg", "-y", "-v", "error", "-i", path]
    if af:
        cmd += ["-af", af]
    cmd += ["-ac", "1", "-ar", str(SR), "-f", "f32le", "-"]
    raw = subprocess.check_output(cmd)
    return np.frombuffer(raw, dtype=np.float32).copy()


def save_wav(path, sig):
    sig = np.clip(sig, -0.98, 0.98).astype(np.float32)
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-",
        "-c:a", "pcm_s16le", path
    ]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    p.communicate(sig.tobytes())
    assert p.returncode == 0


def trim_silence_edges(sig, thresh=0.008, pad_s=0.06):
    win = int(0.01 * SR)
    n = len(sig) // win
    if n == 0:
        return sig
    rms = np.array([np.sqrt(np.mean(sig[i*win:(i+1)*win]**2)) for i in range(n)])
    active = np.where(rms > thresh)[0]
    if len(active) == 0:
        return sig
    pad = int(pad_s * SR)
    s = max(0, active[0] * win - pad)
    e = min(len(sig), (active[-1] + 1) * win + pad)
    return sig[s:e]


def compress_pauses(sig, thresh=0.010, min_pause_s=0.45, target_pause_s=0.22):
    win = int(0.02 * SR)
    n = len(sig) // win
    rms = np.array([np.sqrt(np.mean(sig[i*win:(i+1)*win]**2)) for i in range(n)])
    silent = rms < thresh
    out = []
    i = 0
    while i < n:
        if silent[i]:
            j = i
            while j < n and silent[j]:
                j += 1
            dur = (j - i) * 0.02
            if dur >= min_pause_s:
                keep = int(target_pause_s * SR)
                seg = sig[i*win:min(len(sig), i*win + keep)]
                out.append(seg * 0.2)
            else:
                out.append(sig[i*win:j*win])
            i = j
        else:
            out.append(sig[i*win:(i+1)*win])
            i += 1
    return np.concatenate(out) if out else sig


def make_wind(dur_s, seed=42):
    rng = np.random.default_rng(seed)
    n = int(dur_s * SR)
    white = rng.standard_normal(n).astype(np.float32)
    # Write raw noise through ffmpeg bandpass/lowpass for realistic cold mountain wind
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-",
        "-af", "bandpass=f=320:width_type=h:w=240,lowpass=f=700,tremolo=f=0.14:d=0.45",
        "-f", "f32le", "-ar", str(SR), "-ac", "1", "-"
    ]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    raw, _ = p.communicate(white.tobytes())
    w = np.frombuffer(raw, dtype=np.float32).copy()
    mx = np.max(np.abs(w)) + 1e-6
    return (w / mx)[:n]


def make_sub_drone(dur_s, freq=52.0):
    t = np.linspace(0, dur_s, int(dur_s * SR), endpoint=False, dtype=np.float32)
    sig = 0.6 * np.sin(2 * np.pi * freq * t) + 0.35 * np.sin(2 * np.pi * (freq * 1.5) * t)
    mod = 0.75 + 0.25 * np.sin(2 * np.pi * 0.18 * t)
    return (sig * mod).astype(np.float32)


def make_pa_chime():
    # Two-tone soft industrial PA chime (660 Hz -> 520 Hz)
    t1 = np.linspace(0, 0.16, int(0.16 * SR), endpoint=False, dtype=np.float32)
    t2 = np.linspace(0, 0.24, int(0.24 * SR), endpoint=False, dtype=np.float32)
    c1 = np.sin(2 * np.pi * 660 * t1) * np.exp(-t1 * 12)
    c2 = np.sin(2 * np.pi * 520 * t2) * np.exp(-t2 * 9)
    return np.concatenate([c1, c2]) * 0.25


def make_metal_clang():
    # Realistic inharmonic metallic pipe/jack drop with concrete reverb
    dur = 1.15
    t = np.linspace(0, dur, int(dur * SR), endpoint=False, dtype=np.float32)
    freqs = [412, 687, 1140, 1790, 2630, 3410]
    sig = np.zeros_like(t)
    for f in freqs:
        sig += np.sin(2 * np.pi * f * t) * np.exp(-t * (4.5 + f / 900.0))
    rng = np.random.default_rng(7)
    impact = rng.standard_normal(int(0.03 * SR)).astype(np.float32) * np.exp(-np.linspace(0, 1, int(0.03 * SR)) * 18)
    sig[:len(impact)] += impact * 2.5
    sig = sig / (np.max(np.abs(sig)) + 1e-6)
    # Add concrete tunnel echo via ffmpeg
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-",
        "-af", "aecho=0.8:0.7:75|160:0.45|0.25",
        "-f", "f32le", "-ar", str(SR), "-ac", "1", "-"
    ]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    raw, _ = p.communicate(sig.astype(np.float32).tobytes())
    return np.frombuffer(raw, dtype=np.float32).copy()


def main():
    voice_parts = []
    timeline = {}
    cur_t = 0.40  # 0.4s lead-in ambience
    voice_parts.append(np.zeros(int(cur_t * SR), dtype=np.float32))

    for cid, path, tempo, gap_after in CHUNKS:
        if cid == "s3p1-02r":
            af = "highpass=f=380,lowpass=f=2800,acompressor=threshold=-18dB:ratio=4,aecho=0.8:0.75:60:0.35"
            sig = load_pcm(path, af=af)
            sig = trim_silence_edges(sig, thresh=0.006, pad_s=0.08)
            chime = make_pa_chime()
            sig = np.concatenate([chime, np.zeros(int(0.12 * SR), dtype=np.float32), sig * 0.92])
        else:
            af = f"atempo={tempo:.3f}" if abs(tempo - 1.0) > 0.001 else None
            sig = load_pcm(path, af=af)
            sig = trim_silence_edges(sig, thresh=0.008, pad_s=0.06)
            sig = compress_pauses(sig)
            # Peak normalize each chunk gently for even voice presence
            rms = np.sqrt(np.mean(sig**2)) + 1e-6
            sig = sig * (0.14 / rms)

        st = cur_t
        en = cur_t + len(sig) / SR
        timeline[cid] = (st, en)
        voice_parts.append(sig)
        voice_parts.append(np.zeros(int(gap_after * SR), dtype=np.float32))
        cur_t = en + gap_after
        print(f"  {cid:9s}: [{st:6.2f}s -> {en:6.2f}s] (dur={en-st:5.2f}s, gap={gap_after:.2f}s)")

    voice = np.concatenate(voice_parts)
    total_s = len(voice) / SR
    print(f"Total voice track: {total_s:.2f}s ({int(total_s//60):02d}:{total_s%60:05.2f})")

    # Build cinema SFX & ambience bed (same length as voice)
    bed = np.zeros_like(voice)

    def add_at(dst, src, t_sec, gain=1.0, fade_in=0.3, fade_out=0.5):
        i0 = int(t_sec * SR)
        if i0 >= len(dst):
            return
        n = min(len(src), len(dst) - i0)
        seg = src[:n].copy()
        fi = min(n, int(fade_in * SR))
        fo = min(n, int(fade_out * SR))
        if fi > 0:
            seg[:fi] *= np.linspace(0, 1, fi, dtype=np.float32)
        if fo > 0:
            seg[-fo:] *= np.linspace(1, 0, fo, dtype=np.float32)
        dst[i0:i0+n] += seg * gain

    # 1. Cold Open (0 -> end of s3p1-02r): subtle ominous sub-bass drone + soft red-alert pulse
    co_end = timeline["s3p1-02r"][1]
    drone_co = make_sub_drone(co_end + 0.1, freq=48.0)
    # Soft rhythmic alarm pulse every 1.5s during s3p1-01
    t_co = np.linspace(0, co_end, len(drone_co), endpoint=False, dtype=np.float32)
    pulse = np.maximum(0, np.sin(2 * np.pi * (1/1.5) * t_co))**8 * np.sin(2 * np.pi * 440 * t_co) * 0.12
    add_at(bed, drone_co * 0.16 + pulse * 0.25, 0.0, gain=1.0, fade_in=0.3, fade_out=0.08)
    # NOTE: Strict 0.85s DEAD SILENCE between co_end and timeline["s3p1-03"][0]!

    # 2. Mountain Wind Ambience (Day 128 road -> tunnel exit, starting smoothly into s3p1-03)
    w_start = timeline["s3p1-03"][0] + 12.0  # right at "برمی‌گردیم به چهارده روز قبل"
    w_end = timeline["s3p1-13"][1]
    wind = make_wind(w_end - w_start + 1.0)
    add_at(bed, wind, w_start, gain=0.055, fade_in=1.5, fade_out=1.5)

    # 3. Real Human Heartbeat during silent tunnel clearance (s3p1-10 -> first half of s3p1-11)
    hb_path = f"{BASE}/sfx/heartbeat.ogg"
    if os.path.exists(hb_path):
        hb_raw = load_pcm(hb_path, af="lowpass=f=220")
        hb_raw = hb_raw / (np.max(np.abs(hb_raw)) + 1e-6)
        hb_start = timeline["s3p1-10"][0]
        hb_dur = (timeline["s3p1-11"][0] + 18.0) - hb_start
        reps = int(np.ceil((hb_dur * SR) / len(hb_raw)))
        hb_loop = np.tile(hb_raw, reps)[:int(hb_dur * SR)]
        add_at(bed, hb_loop, hb_start, gain=0.18, fade_in=1.0, fade_out=0.6)

    # 4. Metallic jack drop clang right around "می‌خوره کف بتنی تونل!" (~21.5s into s3p1-11)
    clang = make_metal_clang()
    clang_t = timeline["s3p1-11"][0] + 21.8
    add_at(bed, clang, clang_t, gain=0.34, fade_in=0.005, fade_out=0.25)

    # 5. Action Sub-Bass Tension Swell during tunnel escape (s3p1-12)
    esc_s, esc_e = timeline["s3p1-12"]
    add_at(bed, make_sub_drone(esc_e - esc_s + 1.0, freq=58.0), esc_s - 0.5, gain=0.14, fade_in=0.6, fade_out=1.2)

    # 6. Hitchcockian Closing Drone + J-Cut Metallic Gate Hum into Part 2 (s3p1-14)
    c14_s, c14_e = timeline["s3p1-14"]
    add_at(bed, make_sub_drone(total_s - c14_s, freq=44.0), c14_s, gain=0.15, fade_in=1.2, fade_out=0.4)

    mixed = voice + bed
    raw_wav = f"{WORK}/s3p1_mixed_raw.wav"
    save_wav(raw_wav, mixed)

    # Loudness normalize to -16 LUFS and encode final 192k MP3
    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-i", raw_wav,
        "-af", "loudnorm=I=-16:TP=-1.5:LRA=11",
        "-c:a", "libmp3lame", "-b:a", "192k", "-ar", str(SR),
        OUT_MP3
    ], check=True)
    sz = os.path.getsize(OUT_MP3) / (1024 * 1024)
    print(f"SAVED FINAL AUDIO MASTER: {OUT_MP3} ({sz:.2f} MB, {total_s:.2f}s)")

    # Save exact chunk timeline + run Whisper on final MP3 for exact video shot sync
    model = WhisperModel("small", device="cpu", compute_type="int8")
    segs, _ = model.transcribe(OUT_MP3, language="fa", word_timestamps=True)
    asr = [{"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()} for s in segs]
    with open(f"{BASE}/asr_final.json", "w", encoding="utf-8") as f:
        json.dump({"duration": round(total_s, 2), "chunks": timeline, "segments": asr}, f, ensure_ascii=False, indent=2)
    print(f"Saved Whisper timeline ({len(asr)} segments) to {BASE}/asr_final.json")


if __name__ == "__main__":
    main()
