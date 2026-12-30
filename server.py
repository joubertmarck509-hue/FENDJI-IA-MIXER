"""Fendji AI Mixer backend. Rule-based DSP, not a trained AI model."""
import json, re, shutil, subprocess, sys, tempfile, threading, time, types, uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from flask import Flask, abort, jsonify, request, send_file
from scipy import signal
from scipy.ndimage import maximum_filter1d, uniform_filter1d


class FFmpegAudio:
    """Used when SoundFile is not installed. Needs ffmpeg and ffprobe on PATH."""
    class LibsndfileError(Exception):
        pass

    @staticmethod
    def _input(path):  # force the container so a disguised playlist cannot be opened
        return ["-protocol_whitelist", "file,pipe", "-f", Path(path).suffix[1:].lower(), "-i", str(path)]

    @classmethod
    def _run(cls, cmd, data=None):
        try:
            return subprocess.run(cmd, input=data, capture_output=True, check=True, timeout=180).stdout
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            raise cls.LibsndfileError()

    @classmethod
    def info(cls, path):
        j = json.loads(cls._run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", *cls._input(path)]))
        a = next((x for x in j.get("streams", []) if x.get("codec_type") == "audio"), None)
        if not a:
            raise cls.LibsndfileError()
        return types.SimpleNamespace(samplerate=int(a["sample_rate"]), channels=int(a["channels"]),
                                     duration=float(j["format"].get("duration", 0)))

    @classmethod
    def read(cls, path, **_):
        i = cls.info(path)
        raw = cls._run(["ffmpeg", "-v", "error", *cls._input(path), "-map", "0:a:0", "-t", "361", "-f", "f32le", "-"])
        return np.frombuffer(raw, np.float32).reshape(-1, i.channels).copy(), i.samplerate

    @classmethod
    def write(cls, path, x, rate, subtype="PCM_16", format="WAV"):
        codec = ["-f", "mp3", "-b:a", "256k"] if format == "MP3" else \
            ["-f", "wav", "-c:a", "pcm_s24le" if subtype == "PCM_24" else "pcm_s16le"]
        cls._run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ar", str(rate), "-ac", str(x.shape[1]),
                  "-i", "-", *codec, str(path)], x.astype(np.float32).tobytes())


try:
    import soundfile as sf
except (ImportError, OSError):
    sf = FFmpegAudio

SR, MAX_SECONDS, ALLOWED = 44100, 360, {".wav", ".mp3", ".flac", ".ogg"}
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 150 * 1024 * 1024
WORK = Path(tempfile.mkdtemp(prefix="fendji_"))
JOBS, pool, lock = {}, ThreadPoolExecutor(max_workers=1), threading.Lock()


class UserError(Exception):
    pass


def db(x):
    return float(20 * np.log10(max(float(x), 1e-9)))


def gain(d):
    return 10 ** (d / 20)


def load(path):
    try:
        info = sf.info(path)
        if info.duration > MAX_SECONDS or info.channels > 2 or not 8000 <= info.samplerate <= 192000:
            raise UserError("Use mono or stereo audio, 8-192 kHz, up to 6 minutes.")
        x, rate = sf.read(path, dtype="float32", always_2d=True)
    except sf.LibsndfileError:
        raise UserError("A file is damaged or is not real audio.")
    if len(x) < rate or not np.isfinite(x).all() or np.abs(x).max() < 1e-4:
        raise UserError("A file is silent, invalid or shorter than 1 second.")
    if rate != SR:
        x = signal.resample_poly(x, SR, rate, axis=0)
    return np.repeat(x, 2, axis=1) if x.shape[1] == 1 else x


def active_rms(x):
    """RMS of the parts that are actually playing (ignores pauses)."""
    n = SR // 10
    r = np.array([np.sqrt(np.mean(x[i:i + n] ** 2)) for i in range(0, len(x), n)])
    return float(np.sqrt(np.mean(r[r > r.max() * 0.1] ** 2)))


def analyze(x):
    n = SR // 20
    blocks = [np.sqrt(np.mean(x[i:i + n] ** 2)) for i in range(0, len(x), n)]
    a = {"seconds": round(len(x) / SR, 1), "peak_db": round(db(np.abs(x).max()), 1),
         "rms_db": round(db(active_rms(x)), 1),
         "quiet_part_db": round(db(np.percentile(blocks, 10)), 1),
         "clipped_percent": round(float(np.mean(np.abs(x) >= 0.999) * 100), 3)}
    a["warnings"] = (["Clipping detected. Re-record if possible."] if a["clipped_percent"] > 0.01 else []) + \
                    (["Very quiet recording."] if a["rms_db"] < -35 else [])
    return a


def highpass(x, hz):
    return signal.sosfilt(signal.butter(2, hz, "highpass", fs=SR, output="sos"), x, axis=0)


def peaking(x, hz, d, q=1.0):
    A, w = 10 ** (d / 40), 2 * np.pi * hz / SR
    al = np.sin(w) / (2 * q)
    b = [1 + al * A, -2 * np.cos(w), 1 - al * A]
    a = [1 + al / A, -2 * np.cos(w), 1 - al / A]
    return signal.lfilter(b, a, x, axis=0)


def denoise(x, amount):
    """Spectral gate. The noise profile comes from the quietest 10% of frames."""
    if amount <= 0:
        return x
    _, _, z = signal.stft(x.T, fs=SR, nperseg=2048)
    mag = np.abs(z).mean(axis=0)
    energy = mag.sum(axis=0)
    noise = mag[:, energy <= np.percentile(energy, 10)].mean(axis=1, keepdims=True)
    mask = np.clip(1 - 1.5 * noise / (mag + 1e-9), gain(-18 * amount), 1)
    mask = uniform_filter1d(mask, 5, axis=1)
    y = signal.istft(z * mask, fs=SR, nperseg=2048)[1].T
    return y[:len(x)]


def compress(x, above_db, ratio, attack=0.01, release=0.15):
    """Threshold is relative to the signal's own level, so quiet files work too."""
    hop = SR // 200
    threshold = db(active_rms(x)) + above_db
    env, out, level = [], -120.0, -120.0
    for i in range(0, len(x), hop):
        now = db(np.sqrt(np.mean(x[i:i + hop] ** 2)))
        k = np.exp(-hop / SR / (attack if now > level else release))
        level = k * level + (1 - k) * now
        env.append(-max(0, level - threshold) * (1 - 1 / ratio))
    g = np.interp(np.arange(len(x)), np.arange(len(env)) * hop, env)
    return x * gain(1) ** g[:, None]


def effects(x, reverb, delay, beat=0.56):
    wet = x.copy()
    if reverb > 0:
        rng, n = np.random.default_rng(7), int(SR * np.clip(2 * beat, 0.8, 1.6))
        ir = rng.standard_normal((n, 2)) * np.exp(-np.linspace(0, 7, n))[:, None]
        ir[:int(SR * 0.02)] = 0
        ir /= np.sqrt((ir ** 2).sum(axis=0))
        send = highpass(x, 200)
        wet += reverb * 0.5 * signal.fftconvolve(send, ir, axes=0)[:len(x)]
    for tap in (1, 2, 3):
        d = int(SR * beat / 2) * tap
        if delay > 0 and d < len(x):
            wet[d:] += delay * 0.35 ** tap * x[:-d]
    return wet


def limit(x, ceiling_db=-1.0):
    c, n = gain(ceiling_db), int(SR * 0.005)
    peak = maximum_filter1d(np.abs(x).max(axis=1), size=4 * n)
    g = uniform_filter1d(np.minimum(1, c / (peak + 1e-9)), size=n)
    return np.clip(x * g[:, None], -c, c)


def master(x, target_db):
    x = compress(highpass(x, 25), 3, 2, 0.03, 0.2)
    for _ in range(2):  # second pass recovers level lost in the limiter
        x = limit(x * gain(np.clip(target_db - db(active_rms(x)), -24, 24)))
    return x


HOP = SR // 100  # 10 ms analysis frames


def flux(x, lo=0, hi=SR / 2):
    """Onset strength inside one frequency band."""
    f, _, z = signal.stft(x.mean(axis=1), fs=SR, nperseg=1024, noverlap=1024 - HOP)
    z = z[(f >= lo) & (f < hi)]
    o = np.maximum(np.diff(np.log1p(100 * np.abs(z)), axis=1, prepend=0), 0).sum(axis=0)
    o = np.maximum(o - uniform_filter1d(o, 50), 0)
    o[:5] = o[-5:] = 0
    return o


def autocorr(o):
    c = o - o.mean()
    a = signal.fftconvolve(c, c[::-1])[len(c) - 1:]
    return a / (a[0] + 1e-9)


def pick_lag(o, near=None):
    """Best beat period in 10 ms frames, searched from 40 to 240 BPM."""
    ac = autocorr(o)
    lags = np.arange(25, min(151, len(o) // 3))
    if near:
        lags = lags[np.abs(lags / near - 1) < 0.07]
    if len(lags) == 0:
        return None, 0
    wide = maximum_filter1d(ac, 3)  # tolerate fractional beat lengths
    # A real beat also repeats every 2 beats and every 4-beat bar.
    score = ac[lags] + 0.5 * wide[np.minimum(lags * 2, len(o) - 1)] + wide[np.minimum(lags * 4, len(o) - 1)]
    prior = np.exp(-0.5 * np.log2(6000 / lags / 110) ** 2)
    i = int(np.argmax(score * prior))
    lag = int(lags[i])
    # Very slow reading with real energy at twice the speed: prefer the faster one.
    half = lag // 2
    if not near and lag > 79 and half >= 25 and ac[half - 1:half + 3].max() > 0.15 * ac[lag]:
        lag = half - 1 + int(np.argmax(ac[half - 1:half + 3]))
    return lag, float(ac[lag])


def candidates(o, main):
    """Alternative tempos with their support relative to the strongest one."""
    ac = autocorr(o)
    lags = np.arange(25, min(151, len(o) // 3))
    peaks = [l for l in lags if ac[l] >= ac[l - 1] and ac[l] >= ac[l + 1] and ac[l] > 0]
    top = max([ac[l] for l in peaks], default=1)
    out = [{"bpm": round(6000 / main, 1), "support": round(float(max(0, ac[int(round(main))]) / top), 2)}]
    octaves = [l for l in (main / 2, main * 2) if 25 <= l < len(lags) + 25]
    for l in octaves + sorted(peaks, key=lambda l: -ac[l]):
        bpm = round(float(6000 / l), 1)
        if len(out) < 4 and all(abs(bpm / c["bpm"] - 1) > 0.04 for c in out):
            out.append({"bpm": bpm, "support": round(float(max(0, ac[int(round(l))]) / top), 2)})
    return out


def method_agreement(o, lag):
    """Second method: Fourier spectrum of the onsets. 1 if it points to a related tempo."""
    spec = np.abs(np.fft.rfft(o - o.mean(), 1 << 18))
    bpm = np.fft.rfftfreq(1 << 18, 0.01) * 60
    keep = (bpm >= 40) & (bpm <= 480)
    ratio = bpm[keep][np.argmax(spec[keep])] / (6000 / lag)
    return 1.0 if any(abs(ratio / r - 1) < 0.04 for r in (0.5, 1, 2)) else 0.6 if \
        any(abs(ratio / r - 1) < 0.04 for r in (0.25, 3, 4)) else 0.0


def label(score):
    return "high" if score >= 70 else "medium" if score >= 45 else "low"


def fit_grid(o, lag):
    smooth, best = uniform_filter1d(o, 3), (-1, lag, 0)
    for p in np.arange(lag - 1, lag + 1, 0.02):
        k = np.arange(max(1, int(len(o) / p) - 1)) * p
        for phase in range(int(p)):
            score = smooth[np.minimum((k + phase).astype(int), len(o) - 1)].mean()
            if score > best[0]:
                best = (score, p, phase)
    return best[1] / 100, best[2] / 100


def tempo_map(x):
    """Tempo in 8 s windows. Kick and snare bands lead, so fast hi-hats do not."""
    o = 2 * flux(x, 0, 200) + flux(x, 200, 4000)
    main, strength = pick_lag(o)
    if not main:
        return {"segments": [], "confidence": "low", "score": 0, "bpm": None, "candidates": [], "evidence": {}}
    local = []
    for a in range(0, max(1, len(o) - 799), 400):
        lag, s = pick_lag(o[a:a + 800])
        if lag and s > 0.1:  # fold half/double readings onto the song tempo
            lag = min((lag / 2, lag, lag * 2), key=lambda v: abs(np.log2(v / main)))
            local.append((a / 100, lag))
    agree = np.mean([abs(l / main - 1) < 0.04 for _, l in local]) if local else 0
    runs = []  # [start, lag, count]
    for t, lag in local:
        if runs and abs(lag / runs[-1][1] - 1) < 0.04:
            runs[-1][2] += 1
        else:
            runs.append([t, lag, 1])
    stable = []
    for r in runs:  # a change must hold for 3 windows
        if r[2] >= 3 and not (stable and abs(r[1] / stable[-1][1] - 1) < 0.04):
            stable.append(r)
    stable = stable or [[0, main, len(local)]]
    total, segments = len(x) / SR, []
    for i, (t, lag, _) in enumerate(stable):
        start = 0 if i == 0 else t + 2
        end = total if i == len(stable) - 1 else stable[i + 1][0] + 2
        piece = o[int(start * 100):int(end * 100)]
        better, _ = pick_lag(piece, lag)
        period, phase = fit_grid(piece, better or int(round(lag)))
        segments.append({"start": round(float(start), 1), "end": round(float(end), 1), "bpm": round(60 / period, 1),
                         "period": float(period), "phase": float(start + phase)})
    covered = sum(r[2] for r in stable) / max(1, len(local))
    first = segments[0]
    smooth = uniform_filter1d(o, 3)
    grid = np.arange(first["phase"], first["end"], first["period"]) * 100
    clarity = smooth[np.clip(grid.astype(int), 0, len(o) - 1)].mean() / (smooth.mean() + 1e-9)
    evidence = {"periodicity": min(1, max(0, strength) / 0.4),
                "windows_agree": float(covered if len(stable) > 1 else agree),
                "methods_agree": method_agreement(o[:int(first["end"] * 100)], first["period"] * 100),
                "beat_clarity": float(np.clip((clarity - 1) / 3, 0, 1))}
    e = list(evidence.values())
    score = round(float(100 * np.sqrt(e[0]) * np.mean(e[1:]) * min(1, (1 + len(local)) / 5)))
    return {"segments": segments, "confidence": label(score), "score": score, "bpm": first["bpm"],
            "candidates": candidates(o[:int(first["end"] * 100)], first["period"] * 100),
            "evidence": {k: round(float(v), 2) for k, v in evidence.items()}}


def silences(x):
    """Stretches of at least 0.5 s that are 45 dB below the loud parts."""
    r = np.array([np.sqrt(np.mean(x[i:i + HOP] ** 2)) for i in range(0, len(x), HOP)])
    quiet = r < max(np.percentile(r, 95) * gain(-45), 1e-5)
    edges = np.flatnonzero(np.diff(np.r_[0, quiet.astype(int), 0]))
    return [(float(a / 100), float(b / 100)) for a, b in zip(edges[::2], edges[1::2]) if b - a >= 50]


def swing_ratio(x, seg):
    """Where the off-beat hi-hat falls inside the beat: 0.5 straight, 0.67 triplet swing."""
    o = flux(x[int(seg["start"] * SR):int(seg["end"] * SR)], 5000)
    pos = ((np.arange(len(o)) / 100 + seg["start"] - seg["phase"]) / seg["period"]) % 1
    hist = np.histogram(pos, bins=50, range=(0, 1), weights=o)[0]
    off = hist[21:36]  # positions 0.42-0.72
    i = 21 + int(np.argmax(off))
    ratio = (i + 0.5) / 50
    return round(float(ratio), 2) if ratio > 0.56 and off.max() > 3 * np.median(hist) else 0.5


def bar_edges(total, tempo):
    segs = tempo["segments"] if tempo["confidence"] != "low" else []
    edges = [0.0]
    for s in segs or [{"start": 0, "end": total, "period": 0.5, "phase": 0}]:
        for t in np.arange(s["phase"], s["end"], 4 * s["period"]):
            if t - edges[-1] > 0.8 and total - t > 0.8:
                edges.append(float(t))
    return edges + [total]


def levels(x, edges):
    return np.array([db(np.sqrt(np.mean(x[int(a * SR):int(b * SR)] ** 2))) for a, b in zip(edges, edges[1:])])


def sections(x, edges):
    """Energy per bar. Bar starts are approximate because beat 1 is unknown."""
    low = signal.sosfilt(signal.butter(4, 150, fs=SR, output="sos"), x, axis=0)
    full, bass = levels(x, edges), levels(low, edges)
    ref, bref = np.median(full[full > full.max() - 30]), np.percentile(bass, 75)
    out = []
    for a, b, level, lo in zip(edges, edges[1:], full, bass):
        kind = "silence" if level < ref - 30 else "break" if level < ref - 7 or lo < bref - 12 else "main"
        if out and out[-1]["type"] == kind:
            out[-1]["end"] = round(float(b), 2)
        else:
            out.append({"type": kind, "start": round(float(a), 2), "end": round(float(b), 2)})
    return out


def structure(x, edges):
    """Group 4-bar blocks that sound alike (harmony + level), then guess roles."""
    blocks = edges[:-1:4] + [edges[-1]]
    if len(blocks) > 2 and blocks[-1] - blocks[-2] < (blocks[1] - blocks[0]) / 2:
        del blocks[-2]
    f, _, z = signal.stft(x.mean(axis=1), fs=SR, nperseg=8192, noverlap=4096)
    use = (f > 80) & (f < 2000)
    pitch = np.round(12 * np.log2(f[use] / 440)).astype(int) % 12
    power = np.abs(z[use]) ** 2
    chroma = np.array([power[pitch == k].sum(axis=0) for k in range(12)])
    level = levels(x, blocks)
    feats, groups, ids = [], [], []
    for a, b in zip(blocks, blocks[1:]):
        part = chroma[:, int(a * SR / 4096):max(int(a * SR / 4096) + 4, int(b * SR / 4096))]
        v = np.concatenate([q.sum(axis=1) / (np.linalg.norm(q.sum(axis=1)) + 1e-9)
                            for q in np.array_split(part, 4, axis=1)]) / 2
        feats.append(v)
    for i, v in enumerate(feats):
        match = next((g for g, j in enumerate(groups) if v @ feats[j] > 0.9 and abs(level[i] - level[j]) < 4), None)
        if match is None:
            match = len(groups)
            groups.append(i)
        ids.append(match)
    repeated = [g for g in set(ids) if ids.count(g) > 1]
    loud = max(repeated, key=lambda g: level[groups[g]], default=None)
    contrast = len(repeated) > 1 and level[groups[loud]] - min(level[groups[g]] for g in repeated) > 1.5
    out = []
    for i, g in enumerate(ids):
        quiet = level[i] < np.median(level) - 3
        role = "likely intro" if i == 0 and quiet else "likely outro" if i == len(ids) - 1 and quiet else \
            "uncertain" if not contrast or g not in repeated else "possible chorus" if g == loud else "possible verse"
        out.append({"start": round(float(blocks[i]), 2), "group": chr(65 + g % 26), "role": role})
    return out


def vocal_activity(v):
    r = np.array([np.sqrt(np.mean(v[i:i + HOP] ** 2)) for i in range(0, len(v), HOP)])
    threshold = max(np.percentile(r, 10) * 3, np.percentile(r, 95) * 0.12)
    on = maximum_filter1d((r > threshold).astype(float), 15) > 0
    starts = [i for i in range(15, len(on)) if on[i] and not on[i - 15:i].any()]
    f = flux(v)
    onsets = [(i + int(np.argmax(f[i:i + 16]))) / 100 for i in starts if len(f[i:i + 16])]
    edges = np.flatnonzero(np.diff(np.r_[1, on.astype(int), 1]))
    pauses = [(a / 100, b / 100) for a, b in zip(edges[::2], edges[1::2]) if b - a >= 200]
    return onsets, pauses, round(float(on.mean() * 100))


def timing(onsets, tempo, swings):
    """Signed distance of phrase starts from the beat and off-beat positions."""
    if tempo["confidence"] == "low":
        return ["Vocal timing: not judged (tempo confidence is low)."]
    notes = []
    for seg, swing in zip(tempo["segments"], swings):
        times = np.array([t for t in onsets if seg["start"] <= t < seg["end"]])
        label = f"Vocal timing {seg['start']:.0f}-{seg['end']:.0f} s"
        if len(times) < 6:
            notes.append(f"{label}: too few phrases to judge.")
            continue
        pos = ((times - seg["phase"]) / seg["period"]) % 1
        d = pos[:, None] - np.array([0, swing, 1])
        dev = d[np.arange(len(d)), np.abs(d).argmin(axis=1)] * seg["period"] * 1000
        ms, spread = np.median(dev), np.median(np.abs(dev - np.median(dev)))
        if spread > 45:
            notes.append(f"{label}: free or loose phrasing, no verdict.")
        elif abs(ms) > 60:
            notes.append(f"{label}: possible issue, phrases about {abs(ms):.0f} ms {'late' if ms > 0 else 'early'} (score {min(1, len(times) / 16) * (1 - spread / 90) * tempo['score']:.0f}/100). Check by ear.")
        else:
            notes.append(f"{label}: no consistent offset found.")
    return notes


def process(job_id, paths, s):
    job, folder = JOBS[job_id], WORK / job_id

    def step(pct, text):
        job.update(progress=pct, stage=text)

    try:
        step(10, "Reading and analyzing")
        audio = {k: load(p) for k, p in paths.items()}
        job["analysis"] = {k: analyze(v) for k, v in audio.items()}
        length = max(map(len, audio.values()))
        audio = {k: np.pad(v, ((0, length - len(v)), (0, 0))) for k, v in audio.items()}
        before = sum(audio.values())
        before = before / max(1, np.abs(before).max() / 0.98)
        sf.write(folder / "before.wav", before, SR, subtype="PCM_16")
        step(20, "Analyzing tempo, structure and vocals")
        music = audio.get("beat", audio.get("mix"))
        tempo = tempo_map(music)
        swings = [swing_ratio(music, s) for s in tempo["segments"]]
        edges = bar_edges(len(music) / SR, tempo)
        parts = sections(music, edges)
        events = [f"{'Beat drops out' if b['type'] != 'main' else 'Beat returns'} near {b['start']:.0f} s"
                  for a, b in zip(parts, parts[1:]) if (a["type"] == "main") != (b["type"] == "main")]
        notes, decisions = [], []
        quiet = silences(music)
        if quiet:
            events.append("Silence: " + ", ".join(f"{a:.1f}-{b:.1f} s" for a, b in quiet[:8]))
        job["structure"] = {"tempo": tempo, "swing": swings, "sections": parts, "events": events,
                            "form": structure(music, edges), "notes": notes, "decisions": decisions}

        def band(x, lo, hi):
            return db(active_rms(signal.sosfilt(signal.butter(2, [lo, hi], "bandpass", fs=SR, output="sos"), x, axis=0)))

        if "vocal" in audio:
            onsets, pauses, percent = vocal_activity(denoise(audio["vocal"], 0.5))
            notes += [f"Vocal active about {percent}% of the song."] + timing(onsets, tempo, swings)
            if pauses:
                notes.append("Vocal pauses: " + ", ".join(f"{a:.0f}-{b:.0f} s" for a, b in pauses[:8]) + ".")
            step(35, "Cleaning and shaping the vocal")
            v = highpass(denoise(audio["vocal"], s["noise"]), 80)
            mud = float(np.clip((band(v, 200, 500) - band(v, 2000, 5000)) / 4, 0, 4))
            presence = float(np.clip((band(v, 200, 500) - band(v, 2000, 5000)) / 6, 0, 3.5))
            v = peaking(peaking(v, 300, -mud), 3500, presence, 0.8)
            loud = levels(v, list(np.arange(0, len(v) / SR, 0.4)))
            spread = float(np.std(loud[loud > loud.max() - 25]))
            ratio = float(np.clip(1.5 + spread / 3, 2, 4))
            v = compress(v, -3, ratio)
            step(55, "Shaping the beat")
            dip = float(np.clip(band(audio["beat"], 1500, 4000) - db(active_rms(audio["beat"])) + 16, 0, 3))
            b = compress(peaking(highpass(audio["beat"], 30), 2500, -dip, 0.8), 3, 1.5)
            v *= gain(db(active_rms(b)) + s["vocal_db"] - db(active_rms(v)))
            step(65, "Balancing each section")
            beat = tempo["segments"][0]["period"] if tempo["confidence"] != "low" else 0.56
            local = levels(b, edges)
            ref = np.median(local[local > local.max() - 30])
            vg, fg = np.ones(length), np.ones(length)
            for a, z, level in zip(edges, edges[1:], local):
                part = slice(int(a * SR), int(z * SR))
                vg[part] = gain(np.clip(0.4 * (level - ref), -2.5, 1.5))
                fg[part] = 1.6 if level < ref - 7 else 1
            vg, fg = (uniform_filter1d(c, SR // 2)[:, None] for c in (vg, fg))
            mix = v * vg + (effects(v, s["reverb"], s["delay"], beat) - v) * fg + b
            decisions += [f"Vocal mud cut {mud:.1f} dB, presence +{presence:.1f} dB, compression {ratio:.1f}:1.",
                          f"Beat mid dip {dip:.1f} dB. Echo every {beat / 2 * 1000:.0f} ms.",
                          "Vocal level follows beat energy bar by bar (-2.5 to +1.5 dB)."]
        else:
            notes.append("Combined file: vocals cannot be separated, so there is no vocal analysis. Beat results may be less accurate.")
            step(50, "Gentle EQ on the combined file")
            cut = float(np.clip((band(audio["mix"], 200, 500) - band(audio["mix"], 2000, 5000)) / 8, 0, 2))
            mix = peaking(audio["mix"], 300, -cut)
            decisions.append(f"Low-mid cut {cut:.1f} dB.")
        step(80, "Mastering")
        out = master(mix, s["target"])
        step(92, "Writing WAV and MP3")
        sf.write(folder / "after.wav", out, SR, subtype="PCM_24")
        sf.write(folder / "after.mp3", out, SR, format="MP3")
        job["result"] = analyze(out)
        job.update(status="done", progress=100, stage="Finished")
    except UserError as e:
        job.update(status="error", error=str(e))
    except Exception:
        app.logger.exception("Processing failed")
        job.update(status="error", error="Processing failed. See the server window for details.")
    finally:
        for p in paths.values():
            Path(p).unlink(missing_ok=True)


def cleanup():
    for key, job in list(JOBS.items()):
        if job["status"] != "working" and time.time() - job["created"] > 3600:
            shutil.rmtree(WORK / key, ignore_errors=True)
            JOBS.pop(key, None)


@app.get("/")
def home():
    return send_file(Path(__file__).with_name("index.html"))


@app.post("/api/jobs")
def create():
    if request.headers.get("X-Fendji") != "1":  # blocks cross-site form posts
        abort(403)
    names = ["mix"] if "mix" in request.files else ["vocal", "beat"]
    files = {n: request.files.get(n) for n in names}
    if not all(f and Path(f.filename).suffix.lower() in ALLOWED for f in files.values()):
        return jsonify(error="Choose WAV, MP3, FLAC or OGG files for every slot."), 400
    limits = {"vocal_db": (-6, 8, 1), "reverb": (0, 1, .25), "delay": (0, 1, .1),
              "noise": (0, 1, .5), "target": (-20, -9, -14)}
    try:
        settings = {k: float(np.clip(float(request.form.get(k, d)), lo, hi))
                    for k, (lo, hi, d) in limits.items()}
        if not np.isfinite(list(settings.values())).all():
            raise ValueError
    except ValueError:
        return jsonify(error="Invalid setting."), 400
    with lock:
        cleanup()
        if sum(j["status"] == "working" for j in JOBS.values()) >= 2:
            return jsonify(error="The studio is busy. Try again shortly."), 429
        job_id = uuid.uuid4().hex
        JOBS[job_id] = {"status": "working", "progress": 0, "stage": "Queued", "created": time.time()}
    folder = WORK / job_id
    folder.mkdir()
    paths = {}
    for n, f in files.items():  # user filenames never touch the disk
        paths[n] = str(folder / (n + Path(f.filename).suffix.lower()))
        f.save(paths[n])
    pool.submit(process, job_id, paths, settings)
    return jsonify(id=job_id), 202


@app.get("/api/jobs/<job_id>")
def status(job_id):
    return jsonify(JOBS.get(job_id) or abort(404))


@app.get("/api/jobs/<job_id>/<name>")
def download(job_id, name):
    if JOBS.get(job_id, {}).get("status") != "done" or name not in {"before.wav", "after.wav", "after.mp3"}:
        abort(404)
    return send_file(WORK / job_id / name, conditional=True)


@app.errorhandler(413)
def too_big(_):
    return jsonify(error="Upload is over 150 MB."), 413


def overlap(found, truth):
    """Precision and recall in 0.1 s steps."""
    f, t = ({i for a, b in spans for i in range(int(a * 10), int(b * 10))} for spans in (found, truth))
    return f"precision {len(f & t) / len(f):.0%}, recall {len(f & t) / len(t):.0%}" if f and t else \
        f"found {len(f) / 10:.1f} s, expected {len(t) / 10:.1f} s"


def evaluate(folder):
    """Name test files like: song__bpm=140__breaks=32-40,60-64__silence=0-2.wav"""
    totals = {"files": 0, "stable": 0, "bpm_files": 0, "exact": 0, "octave": 0}
    for path in sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in ALLOWED):
        tags = dict(re.findall(r"__(bpm|breaks|silence)=([\d.,\-]+?)(?=__|\.\w+$)", path.name))
        spans = lambda k: [tuple(map(float, p.split("-"))) for p in tags[k].split(",")]
        totals["files"] += 1
        print("\n" + path.name)
        try:
            start, x = time.time(), load(str(path))
            t = tempo_map(x)
            edges = bar_edges(len(x) / SR, t)
            breaks = [(p["start"], p["end"]) for p in sections(x, edges) if p["type"] == "break"]
            out = master(x, -14)
            assert np.isfinite(out).all() and np.abs(out).max() <= gain(-0.99), "bad output"
            assert tempo_map(x)["bpm"] == t["bpm"], "analysis not repeatable"
        except Exception as e:
            print("  FAILED:", type(e).__name__, e)
            continue
        totals["stable"] += 1
        print(f"  BPM {t['bpm']} score {t['score']} candidates {[c['bpm'] for c in t['candidates']]}; {time.time() - start:.1f} s")
        if "bpm" in tags and t["bpm"]:
            ratio = t["bpm"] / float(tags["bpm"])
            exact = abs(ratio - 1) < 0.02
            octave = any(abs(ratio / r - 1) < 0.02 for r in (0.5, 2))
            totals["bpm_files"] += 1
            totals["exact"] += exact
            totals["octave"] += octave
            print("  BPM:", "correct" if exact else "half/double" if octave else "WRONG", f"(expected {tags['bpm']})")
        if "breaks" in tags:
            print("  Breaks:", overlap(breaks, spans("breaks")))
        if "silence" in tags:
            print("  Silence:", overlap(silences(x), spans("silence")))
    print("\nTotals:", totals)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--evaluate":
        evaluate(sys.argv[2])
    else:
        app.run(host="127.0.0.1", port=5000)
