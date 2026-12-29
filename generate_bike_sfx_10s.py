"""
Synthesize a realistic 10-second stereo motorcycle sound effect (bike_sfx_10s.wav):
- Throaty twin-cylinder motorcycle engine revving naturally through winding spline corners
- Stereo wind rush modulated by speed
- Wet asphalt tire hiss + two subtle puddle splash bursts (t=2.8s & t=7.2s)
- Echoing forest valley bird calls
"""
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, lfilter

SR = 44100
DUR = 10.0
N = int(SR * DUR)
t = np.linspace(0, DUR, N, endpoint=False)
rng = np.random.default_rng(2027)

def bandpass(sig, low, high, order=3):
    b, a = butter(order, [low / (SR / 2), high / (SR / 2)], btype='band')
    return lfilter(b, a, sig)

def lowpass(sig, cutoff, order=3):
    b, a = butter(order, cutoff / (SR / 2), btype='low')
    return lfilter(b, a, sig)

# Dynamic RPM curve (surge -> corner ease -> accelerate -> cruise -> wind down)
rpm = (
    78.0
    + 28.0 * np.sin(np.pi * t / DUR)
    + 18.0 * np.sin(np.pi * t * 3.0 / DUR)
    + 8.0 * np.sin(2.0 * np.pi * t * 0.45)
)
phase = 2.0 * np.pi * np.cumsum(rpm) / SR
raw_eng = (
    0.52 * np.sin(phase)
    + 0.38 * np.sin(1.5 * phase + 0.25)   # twin-cylinder exhaust thrum
    + 0.26 * np.sin(2.0 * phase)
    + 0.18 * np.tanh(3.0 * np.sin(phase)) # gritty exhaust edge
)
engine = lowpass(raw_eng, 420) * 0.36

# Stereo wind rush (stronger when accelerating)
wind_env = 0.08 + 0.07 * (rpm - 65.0) / 60.0
wind_l = bandpass(rng.standard_normal(N), 240, 1400) * wind_env
wind_r = bandpass(rng.standard_normal(N), 240, 1400) * wind_env

# Wet road tire hiss
tire_l = bandpass(rng.standard_normal(N), 700, 3200) * 0.06
tire_r = bandpass(rng.standard_normal(N), 700, 3200) * 0.06

# Two wet puddle splashes along the winding spline road (t=2.8s & t=7.2s)
splash_l = np.zeros(N)
splash_r = np.zeros(N)
for st, pan in ((2.8, -0.25), (7.2, 0.25)):
    env = np.where((t >= st) & (t < st + 1.1), np.exp(-(t - st) * 3.6) * np.minimum(1.0, (t - st) * 20.0), 0.0)
    sp = bandpass(rng.standard_normal(N), 500, 3800) * env * 0.44
    splash_l += sp * (1.0 - max(0.0, pan))
    splash_r += sp * (1.0 + min(0.0, pan))

# Distant valley birds
birds_l = np.zeros(N)
birds_r = np.zeros(N)
for bt, f1, f2, dc, gl, gr in (
    (0.8, 2150, 2900, 0.16, 0.7, 0.3),
    (1.05, 2480, 1950, 0.15, 0.65, 0.35),
    (4.9, 1900, 2650, 0.17, 0.3, 0.75),
    (8.6, 2550, 1980, 0.15, 0.6, 0.4),
):
    m = (t >= bt) & (t < bt + dc)
    if np.any(m):
        lt = (t[m] - bt) / dc
        bf = f1 + (f2 - f1) * lt
        c = np.sin(2.0 * np.pi * np.cumsum(bf) / SR) * np.sin(np.pi * lt) * 0.055
        birds_l[m] += c * gl
        birds_r[m] += c * gr

left = engine + wind_l + tire_l + splash_l + birds_l
right = engine + wind_r + tire_r + splash_r + birds_r

fade = int(0.12 * SR)
env_edge = np.ones(N)
env_edge[:fade] = np.linspace(0, 1, fade)
env_edge[-fade:] = np.linspace(1, 0, fade)
left *= env_edge
right *= env_edge

peak = max(np.max(np.abs(left)), np.max(np.abs(right)), 1e-6)
stereo = np.stack([left / peak * 0.92, right / peak * 0.92], axis=1)
wavfile.write("bike_sfx_10s.wav", SR, (stereo * 32767).astype(np.int16))
print("SUCCESS: Saved bike_sfx_10s.wav (10.0s stereo, 44.1 kHz)")
