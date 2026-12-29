"""
Generate a realistic 5-second stereo sound effect (sfx_5s.wav):
- Warm multi-harmonic car engine rumble & gentle acceleration
- Wet asphalt tire hiss (stereo slightly panned for realism)
- Two synchronized water puddle splash bursts (t = 1.25s and t = 3.45s) with bubble pops
- Lush jungle breeze & echoing tropical bird calls
"""
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, lfilter

SR = 44100
DUR = 5.0
N = int(SR * DUR)
t = np.linspace(0, DUR, N, endpoint=False)
rng = np.random.default_rng(2026)

def bandpass(sig, low, high, order=3):
    b, a = butter(order, [low / (SR / 2), high / (SR / 2)], btype='band')
    return lfilter(b, a, sig)

def lowpass(sig, cutoff, order=3):
    b, a = butter(order, cutoff / (SR / 2), btype='low')
    return lfilter(b, a, sig)

# 1. Warm car engine rumble + exhaust harmonics
rpm_freq = 52.0 + 18.0 * np.sin(np.pi * t / DUR) + 5.0 * np.sin(2.5 * np.pi * t / DUR)
phase = 2.0 * np.pi * np.cumsum(rpm_freq) / SR
raw_eng = (
    0.58 * np.sin(phase)
    + 0.34 * np.sin(2.0 * phase + 0.3)
    + 0.22 * np.sin(3.0 * phase)
    + 0.16 * np.tanh(2.4 * np.sin(phase))
)
engine = lowpass(raw_eng, 260) * 0.34

# 2. Wet asphalt tire hiss (continuous stereo)
tire_l = bandpass(rng.standard_normal(N), 650, 2900) * 0.085
tire_r = bandpass(rng.standard_normal(N), 650, 2900) * 0.085

# 3. Synchronized Water Puddle Splashes (t=1.25s & t=3.45s)
splash_l = np.zeros(N)
splash_r = np.zeros(N)
for start_t, strength, pan in ((1.25, 1.0, -0.22), (3.45, 0.92, 0.25)):
    env = np.where(
        (t >= start_t) & (t < start_t + 1.05),
        np.exp(-(t - start_t) * 3.5) * np.minimum(1.0, (t - start_t) * 20.0),
        0.0,
    )
    body = bandpass(rng.standard_normal(N), 480, 3600) * env * 0.52 * strength
    sizzle = bandpass(rng.standard_normal(N), 2800, 6800) * env * 0.22 * strength
    splash_l += (body + sizzle) * (1.0 - max(0.0, pan))
    splash_r += (body + sizzle) * (1.0 + min(0.0, pan))

    # Realistic water droplet/bubble pops
    for _ in range(10):
        bt = start_t + 0.06 + rng.random() * 0.72
        bf = 360 + rng.random() * 640
        m = (t >= bt) & (t < bt + 0.07)
        if np.any(m):
            lt = (t[m] - bt) / 0.07
            freq_b = bf * (1.0 + 0.85 * lt)
            pop = np.sin(2.0 * np.pi * np.cumsum(freq_b) / SR) * np.sin(np.pi * lt) * 0.045 * strength
            splash_l[m] += pop * (0.7 + rng.random() * 0.5)
            splash_r[m] += pop * (0.7 + rng.random() * 0.5)

# 4. Jungle breeze & soft canopy rustle
wind_l = lowpass(rng.standard_normal(N), 390) * (0.07 + 0.03 * np.sin(np.pi * t / DUR))
wind_r = lowpass(rng.standard_normal(N), 390) * (0.07 + 0.03 * np.cos(np.pi * t / DUR))

# 5. Distant tropical bird calls
birds_l = np.zeros(N)
birds_r = np.zeros(N)
calls = [
    (0.32, 2120, 2940, 0.14, 0.7, 0.3),
    (0.50, 2480, 1980, 0.15, 0.65, 0.35),
    (2.42, 1890, 2610, 0.16, 0.35, 0.75),
    (2.64, 2260, 2790, 0.13, 0.30, 0.80),
    (4.18, 2590, 1960, 0.16, 0.60, 0.50),
]
for bt, f1, f2, dur_c, gl, gr in calls:
    m = (t >= bt) & (t < bt + dur_c)
    if np.any(m):
        lt = (t[m] - bt) / dur_c
        bf = f1 + (f2 - f1) * lt
        chirp = np.sin(2.0 * np.pi * np.cumsum(bf) / SR) * np.sin(np.pi * lt) * 0.065
        birds_l[m] += chirp * gl
        birds_r[m] += chirp * gr

# Mix stereo channels
left = engine + tire_l + splash_l + wind_l + birds_l
right = engine + tire_r + splash_r + wind_r + birds_r

# Smooth fade edges
fade = int(0.08 * SR)
env_edge = np.ones(N)
env_edge[:fade] = np.linspace(0, 1, fade)
env_edge[-fade:] = np.linspace(1, 0, fade)
left *= env_edge
right *= env_edge

peak = max(np.max(np.abs(left)), np.max(np.abs(right)), 1e-6)
stereo = np.stack([left / peak * 0.92, right / peak * 0.92], axis=1)
wavfile.write("sfx_5s.wav", SR, (stereo * 32767).astype(np.int16))
print("SUCCESS: Saved sfx_5s.wav (5.0s stereo, 44.1 kHz)")
