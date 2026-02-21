"""
ActionEngine: 手でターゲットをタッチするアクション

追加機能:
- ヒットエフェクト（リプル）
- タイマーバー（残り時間の可視化）
- コンボマルチプライヤー（x2, x3, x5）
- スコアポップアップ（+N がふわっと浮く）
"""
import time
import random
import numpy as np
import cv2


# ---------------------------------------------------------------------------
# HandTouch
# ---------------------------------------------------------------------------

class HandTouch:
    _RADIUS = {'easy': 80, 'normal': 55, 'hard': 35}
    _MAX_ACTIVE = 3

    def __init__(self, engine, count: int, timeout: float, difficulty: str = 'normal'):
        self.engine = engine
        self.count = count
        self.timeout = float(timeout)
        self.difficulty = difficulty
        self.radius = self._RADIUS.get(difficulty, 55)
        self.hit_count = 0
        self.targets: list[tuple[int, int]] = []
        self.start_time = time.time()
        self.on_hit = None  # callback(x, y) ヒット時に呼ばれる
        self._hit_effects: list = []  # [(x, y, t)] リプルエフェクト
        self._refill_targets()

    @property
    def elapsed(self) -> float:
        return time.time() - self.start_time

    @property
    def remaining(self) -> float:
        return max(0.0, self.timeout - self.elapsed)

    @property
    def timed_out(self) -> bool:
        return self.elapsed > self.timeout

    def _spawn_point(self) -> tuple[int, int]:
        room = getattr(self.engine, 'room', None)
        zones = [z for z in ('wall', 'floor', 'platform') if room and room.has_zone(z)]
        if zones:
            zone = random.choice(zones)
            return room.sample_point(zone, margin=40)
        w, h = self.engine.proj_w, self.engine.proj_h
        return (random.randint(100, w - 100), random.randint(80, h - 80))

    def _refill_targets(self):
        need = min(self._MAX_ACTIVE, self.count - self.hit_count) - len(self.targets)
        for _ in range(max(0, need)):
            self.targets.append(self._spawn_point())

    def _get_hands(self, lm: dict) -> list[tuple[int, int]]:
        pts = []
        body_parts = (
            # 手（全部位）
            'left_wrist', 'right_wrist',
            'left_pinky', 'right_pinky',
            'left_index', 'right_index',
            'left_thumb', 'right_thumb',
            # 足（全部位）
            'left_ankle',  'right_ankle',
            'left_heel',   'right_heel',
            'left_foot_index', 'right_foot_index',
        )
        for name in body_parts:
            if name in lm and lm[name][3] > 0.3:  # 信頼度閾値も緩める
                px, py = self.engine.cam_to_proj(lm[name][0], lm[name][1])
                pts.append((px, py))
        return pts

    def update(self, pose_data) -> dict | None:
        if self.timed_out:
            return {'completed': False, 'success': False, 'reason': 'timeout',
                    'hit': self.hit_count, 'required': self.count}

        hands = self._get_hands(pose_data.landmarks)
        hit_idx = {
            i for i, (tx, ty) in enumerate(self.targets)
            for hx, hy in hands
            if ((hx - tx) ** 2 + (hy - ty) ** 2) ** 0.5 < self.radius * 1.8
        }
        if hit_idx:
            for i in hit_idx:
                tx, ty = self.targets[i]
                self._hit_effects.append((tx, ty, time.time()))
                if self.on_hit:
                    self.on_hit(tx, ty)
            self.hit_count += len(hit_idx)
            self.targets = [t for i, t in enumerate(self.targets) if i not in hit_idx]
            if self.hit_count >= self.count:
                return {'completed': True, 'success': True,
                        'hit': self.hit_count, 'required': self.count}
            self._refill_targets()
        return None

    def render(self, canvas: np.ndarray):
        now = time.time()
        w, h = self.engine.proj_w, self.engine.proj_h

        # ─── リプルエフェクト ───────────────────────────────────────
        self._hit_effects = [(x, y, t) for x, y, t in self._hit_effects if now - t < 0.6]
        for x, y, t in self._hit_effects:
            age = now - t
            ratio = age / 0.6
            r = int(self.radius + ratio * 120)
            thickness = max(1, int(5 * (1 - ratio)))
            brightness = int(255 * (1 - ratio))
            cv2.circle(canvas, (x, y), r, (brightness, brightness, brightness), thickness)
            cv2.circle(canvas, (x, y), r + 8, (0, brightness, brightness), max(1, thickness - 1))

        # ─── ターゲット ────────────────────────────────────────────
        diff_color = {'easy': (0, 220, 80), 'normal': (0, 180, 255), 'hard': (0, 80, 255)}
        color = diff_color.get(self.difficulty, (0, 180, 255))
        pulse = int(self.radius + 6 * np.sin(now * 5))
        for tx, ty in self.targets:
            cv2.circle(canvas, (tx, ty), pulse, color, -1)
            cv2.circle(canvas, (tx, ty), pulse + 5, (255, 255, 255), 2)
            # 残り時間が少ないとき点滅
            if self.remaining < 3:
                flash = int(abs(np.sin(now * 8)) * 180)
                cv2.circle(canvas, (tx, ty), pulse + 12, (0, flash, 255), 2)

        # ─── タッチカウント HUD ─────────────────────────────────────
        cv2.putText(canvas, f'TOUCH  {self.hit_count}/{self.count}',
                    (20, 130), cv2.FONT_HERSHEY_DUPLEX, 1.0, (0, 180, 255), 2)

        # ─── タイマーバー（画面上端）─────────────────────────────────
        ratio = self.remaining / self.timeout
        bar_w = int(w * ratio)
        bar_h = 16
        bar_y = 0
        cv2.rectangle(canvas, (0, bar_y), (w, bar_y + bar_h), (40, 40, 40), -1)
        if ratio > 0.5:
            bar_color = (0, 200, 80)
        elif ratio > 0.25:
            bar_color = (0, 200, 220)
        else:
            bar_color = (0, 60, 255)
            if self.remaining < 3:
                pulse_alpha = abs(np.sin(now * 6))
                bar_h = int(bar_h + 8 * pulse_alpha)
        cv2.rectangle(canvas, (0, bar_y), (bar_w, bar_y + bar_h), bar_color, -1)


# ---------------------------------------------------------------------------
# ActionEngine
# ---------------------------------------------------------------------------

class ActionEngine:
    def __init__(self, engine):
        self.engine = engine
        self.current_action: HandTouch | None = None
        self.on_complete = None   # callable(result: dict)
        self.on_hit_audio = None  # callable(combo: int) — AudioManager.play_hit
        self.score = 0
        self.combo = 0
        self.best_combo = 0
        self.completed_actions = 0
        self._score_popups: list = []  # [(text, x, y, t, color)]

    # -- Gemini Function Calling エントリポイント --

    def start_hand_touch(self, count: int = 3, timeout: int = 15,
                         difficulty: str = 'normal') -> dict:
        action = HandTouch(self.engine, count, int(timeout), difficulty)
        action.on_hit = self._on_target_hit
        self.current_action = action
        print(f'[ActionEngine] HandTouch x{count} ({difficulty}, {timeout}s)')
        return {'started': True, 'action': 'hand_touch'}

    def _on_target_hit(self, x: int, y: int):
        """ターゲットヒット時（HandTouch から呼ばれる）"""
        if self.on_hit_audio:
            self.on_hit_audio(max(1, self.combo))

    def _combo_multiplier(self) -> int:
        c = self.combo
        if c >= 10: return 5
        if c >= 6:  return 3
        if c >= 3:  return 2
        return 1

    # -- メインループから毎フレーム呼ぶ --

    def update(self, pose_data):
        if self.current_action is None:
            return
        result = self.current_action.update(pose_data)
        if result is not None:
            if result.get('completed'):
                mult = self._combo_multiplier()
                pts = 100 * mult
                self.score += pts
                self.combo += 1
                self.best_combo = max(self.best_combo, self.combo)
                self.completed_actions += 1
                # スコアポップアップ
                cx = self.engine.proj_w // 2
                cy = self.engine.proj_h // 2
                color = (100, 255, 100) if mult == 1 else (0, 255, 220)
                label = f'+{pts}' if mult == 1 else f'+{pts}  x{mult}!'
                self._score_popups.append((label, cx, cy, time.time(), color))
            else:
                self.combo = 0
            result['score'] = self.score
            result['combo'] = self.combo
            self.current_action = None
            if self.on_complete:
                self.on_complete(result)

    def render(self, canvas: np.ndarray):
        now = time.time()

        if self.current_action:
            self.current_action.render(canvas)

        # ─── スコア ───────────────────────────────────────────────
        cv2.putText(canvas, f'SCORE: {self.score}',
                    (20, 50), cv2.FONT_HERSHEY_DUPLEX, 1.4, (255, 255, 100), 2)

        # ─── コンボ表示 ───────────────────────────────────────────
        if self.combo > 1:
            combo_scale = min(2.0, 1.0 + self.combo * 0.08)
            combo_color = (0, 255, 200) if self.combo < 10 else (0, 180, 255)
            cv2.putText(canvas, f'x{self.combo} COMBO!',
                        (20, 90), cv2.FONT_HERSHEY_DUPLEX, combo_scale, combo_color, 2)

        # ─── スコアポップアップ ───────────────────────────────────
        self._score_popups = [(t, x, y, ts, c) for t, x, y, ts, c in self._score_popups
                              if now - ts < 1.5]
        for text, x, y, ts, color in self._score_popups:
            age = now - ts
            oy = int(age * 100)
            alpha_val = max(0, 1.0 - age / 1.5)
            scale = 1.2 + (1 - alpha_val) * 0.5
            fade_color = tuple(int(c * alpha_val) for c in color)
            cv2.putText(canvas, text, (x - 60, y - oy),
                        cv2.FONT_HERSHEY_DUPLEX, scale, fade_color, 3)

    def get_state(self) -> dict:
        return {
            'action_active':    self.current_action is not None,
            'remaining_time':   round(self.current_action.remaining, 1) if self.current_action else 0,
            'hit':              self.current_action.hit_count if self.current_action else 0,
            'required':         self.current_action.count if self.current_action else 0,
            'score':            self.score,
            'combo':            self.combo,
            'best_combo':       self.best_combo,
            'completed_actions': self.completed_actions,
        }
