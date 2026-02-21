"""
AudioManager: SE再生
sounds/<name>.wav があれば再生、なければ動的生成ビープ。
コンボ数でピッチが上がるヒット音、カウントダウン音に対応。
"""
import os
import numpy as np

# sounds/ ディレクトリ（プロジェクトルート直下）← ユーザーがここに置く
_SOUNDS_DIR = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', 'sounds'))
# 後方互換: assets/se/ も確認
_SE_DIR_LEGACY = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', 'assets', 'se'))

# コンボ段階によるピッチ倍率
_COMBO_PITCHES = [1.0, 1.15, 1.3, 1.5, 1.75, 2.0]

# 動的生成ビープのデフォルトパラメータ
_SE_PARAMS = {
    'hit':         (440,   80, 0.7),
    'miss':        (180,  200, 0.5),
    'complete':    (880,  300, 0.9),
    'combo':       (1000,  80, 0.8),
    'timeout':     (120,  400, 0.6),
    'countdown':   (660,   80, 0.8),
    'start':       (880,  600, 1.0),
    'record':      (1100, 500, 1.0),
    'achievement': (770,  300, 0.9),
}


class AudioManager:
    def __init__(self):
        self.master_volume = 1.0
        self._pygame = None
        self._init_pygame()

    def _init_pygame(self):
        try:
            import pygame
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)
            self._pygame = pygame
            print('[AudioManager] pygame ready ✓')
            os.makedirs(_SOUNDS_DIR, exist_ok=True)
        except Exception as e:
            print(f'[AudioManager] pygame unavailable: {e}')

    def _find_sound(self, name: str):
        for d in (_SOUNDS_DIR, _SE_DIR_LEGACY):
            p = os.path.join(d, f'{name}.wav')
            if os.path.exists(p):
                return p
        return None

    def play_se(self, event_name: str):
        if self._pygame is None:
            return
        path = self._find_sound(event_name)
        if path:
            try:
                sound = self._pygame.mixer.Sound(path)
                sound.set_volume(self.master_volume)
                sound.play()
                return
            except Exception:
                pass
        self._generate_beep(event_name)

    def play_hit(self, combo: int = 1):
        """コンボ数に応じてピッチが上がるヒット音"""
        if self._pygame is None:
            return
        idx = min(combo - 1, len(_COMBO_PITCHES) - 1)
        pitch = _COMBO_PITCHES[idx]
        path = self._find_sound('hit')
        if path:
            try:
                sound = self._pygame.mixer.Sound(path)
                sound.set_volume(self.master_volume)
                sound.play()
                return
            except Exception:
                pass
        self._beep(int(440 * pitch), 80, 0.7)

    def play_countdown(self, n: int):
        """3, 2, 1 のカウントダウン音（n=0 で GO! 音）"""
        if self._pygame is None:
            return
        if n == 0:
            self.play_se('start')
            return
        path = self._find_sound('countdown')
        if path:
            try:
                sound = self._pygame.mixer.Sound(path)
                sound.set_volume(self.master_volume)
                sound.play()
                return
            except Exception:
                pass
        freq = {3: 440, 2: 550, 1: 660}.get(n, 440)
        self._beep(freq, 80, 0.9)

    def _generate_beep(self, event_name: str):
        freq, dur, vol = _SE_PARAMS.get(event_name, (440, 150, 0.5))
        self._beep(freq, dur, vol)

    def _beep(self, freq: int, duration_ms: int, volume: float):
        if self._pygame is None:
            return
        vol = volume * self.master_volume
        rate = 44100
        n = int(rate * duration_ms / 1000)
        t = np.linspace(0, duration_ms / 1000, n, False)
        wave = np.sin(2 * np.pi * freq * t)
        fade = np.linspace(1.0, 0.0, n)
        wave = (wave * fade * 32767 * vol).astype(np.int16)
        stereo = np.column_stack([wave, wave])
        try:
            sound = self._pygame.sndarray.make_sound(stereo)
            sound.play()
        except Exception:
            pass

    def play_bgm(self, filename: str = 'bgm', volume: float = 0.4):
        """BGM をループ再生（pygame.mixer.music を使用）"""
        if self._pygame is None:
            return
        for ext in ('wav', 'mp3', 'ogg'):
            for d in (_SOUNDS_DIR, _SE_DIR_LEGACY):
                path = os.path.join(d, f'{filename}.{ext}')
                if os.path.exists(path):
                    try:
                        self._pygame.mixer.music.load(path)
                        self._pygame.mixer.music.set_volume(volume)
                        self._pygame.mixer.music.play(-1)  # -1 = 無限ループ
                        print(f'[AudioManager] BGM: {path}')
                        return
                    except Exception as e:
                        print(f'[AudioManager] BGM error: {e}')
        print('[AudioManager] BGM file not found')

    def stop_bgm(self):
        if self._pygame:
            self._pygame.mixer.music.stop()

    def set_duck_volume(self, ducking: bool):
        self.master_volume = 0.3 if ducking else 1.0
