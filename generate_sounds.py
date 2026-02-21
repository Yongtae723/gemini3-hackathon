"""
サウンドファイル生成スクリプト
sounds/ ディレクトリに全 WAV ファイルを生成する
"""
import os
import wave
import struct
import math

RATE = 44100
OUT_DIR = os.path.join(os.path.dirname(__file__), 'sounds')
os.makedirs(OUT_DIR, exist_ok=True)


def write_wav(filename: str, frames: list[float], rate: int = RATE):
    path = os.path.join(OUT_DIR, filename)
    with wave.open(path, 'w') as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(rate)
        for s in frames:
            v = int(max(-1.0, min(1.0, s)) * 32767)
            f.writeframes(struct.pack('<hh', v, v))
    print(f'  生成: {filename}')


def sine(freq: float, t: float, phase: float = 0.0) -> float:
    return math.sin(2 * math.pi * freq * t + phase)


def envelope(t: float, total: float, attack: float = 0.01, release: float = 0.15) -> float:
    if t < attack:
        return t / attack
    if t > total - release:
        return (total - t) / release
    return 1.0


# ─── hit.wav ─── 短いピン音（コンボでピッチ変化するのは AudioManager 側）
def gen_hit():
    dur = 0.12
    n = int(RATE * dur)
    frames = []
    for i in range(n):
        t = i / RATE
        env = math.exp(-t * 30)
        s = sine(880, t) * env * 0.8
        frames.append(s)
    write_wav('hit.wav', frames)


# ─── countdown.wav ─── カウントダウン ピッ
def gen_countdown():
    dur = 0.10
    n = int(RATE * dur)
    frames = []
    for i in range(n):
        t = i / RATE
        env = math.exp(-t * 20)
        s = sine(660, t) * env * 0.9
        frames.append(s)
    write_wav('countdown.wav', frames)


# ─── start.wav ─── GO! 上昇スウィープ
def gen_start():
    dur = 0.5
    n = int(RATE * dur)
    frames = []
    for i in range(n):
        t = i / RATE
        freq = 440 + 880 * (t / dur)  # 440 → 1320 Hz にスウィープ
        env = envelope(t, dur, 0.01, 0.1)
        s = sine(freq, t) * env * 0.9
        frames.append(s)
    write_wav('start.wav', frames)


# ─── complete.wav ─── クリア 和音ファンファーレ
def gen_complete():
    dur = 0.5
    n = int(RATE * dur)
    notes = [(523, 0.0), (659, 0.12), (784, 0.24), (1047, 0.34)]  # C E G C'
    frames = [0.0] * n
    for freq, start_t in notes:
        start_i = int(start_t * RATE)
        note_dur = dur - start_t
        note_n = int(note_dur * RATE)
        for j in range(min(note_n, n - start_i)):
            t = j / RATE
            env = math.exp(-t * 4) * 0.7
            frames[start_i + j] += sine(freq, t) * env
    # 正規化
    mx = max(abs(s) for s in frames) or 1.0
    frames = [s / mx * 0.9 for s in frames]
    write_wav('complete.wav', frames)


# ─── timeout.wav ─── ブーン（低音）
def gen_timeout():
    dur = 0.4
    n = int(RATE * dur)
    frames = []
    for i in range(n):
        t = i / RATE
        env = envelope(t, dur, 0.02, 0.2)
        s = (sine(120, t) * 0.7 + sine(90, t) * 0.3) * env * 0.8
        frames.append(s)
    write_wav('timeout.wav', frames)


# ─── achievement.wav ─── キラキラ上昇
def gen_achievement():
    dur = 0.6
    n = int(RATE * dur)
    notes = [523, 659, 784, 1047, 1319]  # C E G C' E'
    frames = [0.0] * n
    step = dur / len(notes)
    for k, freq in enumerate(notes):
        start_i = int(k * step * RATE)
        note_n = int(step * RATE * 1.5)
        for j in range(min(note_n, n - start_i)):
            t = j / RATE
            env = math.exp(-t * 8) * 0.6
            frames[start_i + j] += sine(freq, t) * env
    mx = max(abs(s) for s in frames) or 1.0
    frames = [s / mx * 0.85 for s in frames]
    write_wav('achievement.wav', frames)


# ─── record.wav ─── NEW RECORD ジャジャーン
def gen_record():
    dur = 0.8
    n = int(RATE * dur)
    chords = [(523, 659, 784), (659, 784, 1047)]  # C和音 → G和音
    frames = [0.0] * n
    for ci, chord in enumerate(chords):
        start_i = int(ci * 0.35 * RATE)
        for freq in chord:
            chord_n = int(0.5 * RATE)
            for j in range(min(chord_n, n - start_i)):
                t = j / RATE
                env = math.exp(-t * 3) * 0.5
                frames[start_i + j] += sine(freq, t) * env
    mx = max(abs(s) for s in frames) or 1.0
    frames = [s / mx * 0.9 for s in frames]
    write_wav('record.wav', frames)


# ─── combo.wav ─── コンボ達成（高い和音）
def gen_combo():
    dur = 0.3
    n = int(RATE * dur)
    freqs = [784, 1047, 1319]  # G C' E'
    frames = [0.0] * n
    for freq in freqs:
        for i in range(n):
            t = i / RATE
            env = math.exp(-t * 8) * 0.5
            frames[i] += sine(freq, t) * env
    mx = max(abs(s) for s in frames) or 1.0
    frames = [s / mx * 0.85 for s in frames]
    write_wav('combo.wav', frames)


if __name__ == '__main__':
    print(f'sounds/ に WAV ファイルを生成します...')
    gen_hit()
    gen_countdown()
    gen_start()
    gen_complete()
    gen_timeout()
    gen_achievement()
    gen_record()
    gen_combo()
    print(f'\n完了！ {OUT_DIR}/ に {len(os.listdir(OUT_DIR))} ファイル生成しました。')
