"""AutoTune launch soundtrack: 26 s, 120 BPM, A minor. Music + effects on one beat grid (beat = 0.5 s from frame 0).
Standard library only. Writes music.wav (44.1 kHz, 16-bit stereo)."""
import math, random, struct, wave

SR, DUR, BEAT = 44100, 26.0, 0.5
N = int(SR * DUR)
L = [0.0] * N
R = [0.0] * N
random.seed(7)

def hz(midi): return 440 * 2 ** ((midi - 69) / 12)

def add(t0, samples, gain=1.0, pan=0.0):
    i0 = int(t0 * SR)
    gl, gr = gain * (1 - max(0, pan)), gain * (1 + min(0, pan))
    for k, v in enumerate(samples):
        i = i0 + k
        if 0 <= i < N:
            L[i] += v * gl; R[i] += v * gr

def env(n, a=0.005, d=0.2, curve=4.0):
    na = max(1, int(a * SR))
    return [k / na if k < na else math.exp(-curve * (k - na) / (d * SR)) for k in range(n)]

def pluck(f, length, bright=0.6):                      # soft square-ish pluck with a falling filter feel
    n = int(length * SR); e = env(n, 0.004, length * 0.6)
    out, ph = [], 0.0
    for k in range(n):
        ph += f / SR
        s = math.sin(2 * math.pi * ph) + bright * (1 - k / n) * 0.35 * math.sin(6 * math.pi * ph)
        out.append(s * e[k])
    return out

def kick():
    n = int(0.35 * SR); out = []
    for k in range(n):
        t = k / SR; f = 45 + 90 * math.exp(-t * 30)
        out.append(math.sin(2 * math.pi * f * t) * math.exp(-t * 9))
    return out

def clap():
    n = int(0.18 * SR)
    return [random.uniform(-1, 1) * math.exp(-k / SR * 28) * (0.6 + 0.4 * ((k // 300) % 2)) for k in range(n)]

def hat():
    n = int(0.05 * SR)
    return [random.uniform(-1, 1) * math.exp(-k / SR * 90) for k in range(n)]

def squelch():                                         # rot taking a hex: low wet pitch drop
    n = int(0.22 * SR); out = []
    for k in range(n):
        t = k / SR; f = 180 * math.exp(-t * 9) + 60
        out.append(math.sin(2 * math.pi * f * t + 2 * math.sin(2 * math.pi * 30 * t)) * math.exp(-t * 14))
    return out

def chime(midis, length=1.4):                          # BLOCKED: bright bell in key
    n = int(length * SR); out = [0.0] * n
    for m in midis:
        f = hz(m)
        for k in range(n):
            t = k / SR
            out[k] += (math.sin(2 * math.pi * f * t) + 0.4 * math.sin(2 * math.pi * f * 2.76 * t) * math.exp(-t * 6)) * math.exp(-t * 3.2)
    return out

def whoosh(length):
    n = int(length * SR); out, lp = [], 0.0
    for k in range(n):
        x = k / n; a = 0.02 + 0.5 * x ** 2
        lp += a * (random.uniform(-1, 1) - lp)
        out.append(lp * x ** 1.5)
    return out

def pad(midis, length):                                # warm sustained chord for the outro
    n = int(length * SR); out = []
    for k in range(n):
        t = k / SR; e = min(1, t / 0.08) * math.exp(-t * 1.1)
        out.append(sum(math.sin(2 * math.pi * hz(m) * t) for m in midis) / len(midis) * e)
    return out

# --- arrangement (A minor), polished: soft kick, warm bass, glassy arp ---
A1, C2, E2, G1, F1 = 33, 36, 40, 31, 29
bass_bar = [A1, A1, C2, A1, F1, F1, G1, G1]
arp = [69, 72, 76, 79, 81, 79, 76, 72]                 # A C E G A ...

for b in range(6): add(b * BEAT, kick(), 0.4)          # hook: heartbeat
for i in range(4): add(1.0 + i * BEAT, pluck(hz(A1), 0.45, 0.2), 0.3)
add(2.0, whoosh(1.0), 0.35)

t = 3.0
while t < 22.5 - 1e-6:                                 # groove 3.0-22.5
    bi = round((t - 3.0) / BEAT)
    add(t, kick(), 0.55)
    if bi % 2 == 1: add(t, clap(), 0.14, pan=0.1)
    add(t + BEAT / 2, hat(), 0.07, pan=-0.3)
    bp = bi % 4
    for e in range(2):
        add(t + e * BEAT / 2, pluck(hz(bass_bar[(bp * 2 + e) % 8]), 0.24, 0.4), 0.36)
    if t >= 6.5:
        for e in range(2):
            m = arp[(bp * 2 + e) % 8] + (12 if t >= 15.0 else 0)
            add(t + e * BEAT / 2, pluck(hz(m), 0.16, 0.7), 0.07, pan=0.35 if e else -0.35)
    t += BEAT

add(3.5, chime([45, 52], 1.0), 0.16)                   # title: low bell in A
for i in range(4): add(7.5 + i * 0.25, pluck(hz(88), 0.12, 0.9), 0.06, pan=0.2)  # shortlist rows tick in
add(12.75, kick(), 0.35); add(12.75, pad([45, 52, 57], 0.8), 0.12)   # decision lands
add(15.5, chime([81, 88, 93]), 0.12)                   # 0.93
add(18.75, chime([76, 81, 88], 1.2), 0.11)             # 0 bytes
add(22.5, pad([45, 52, 60, 64], 3.5), 0.3); add(22.5, kick(), 0.5)  # outro: A minor, warm

fade0 = int(24.8 * SR)
for i in range(fade0, N):
    g = 1 - (i - fade0) / (N - fade0); L[i] *= g; R[i] *= g
peak = max(max(abs(x) for x in L), max(abs(x) for x in R)) or 1
with wave.open("music.wav", "wb") as w:
    w.setnchannels(2); w.setsampwidth(2); w.setframerate(SR)
    fr = bytearray()
    for a, b in zip(L, R):
        a = math.tanh(1.2 * a / peak) * 0.8; b = math.tanh(1.2 * b / peak) * 0.8
        fr += struct.pack("<hh", int(a * 32767), int(b * 32767))
    w.writeframes(bytes(fr))
print("music.wav written")
