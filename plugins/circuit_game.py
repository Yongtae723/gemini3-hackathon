"""
Circuit Training Game
手でターゲットをタッチ × Gemini キューコーチ

UX 機能:
- 3, 2, 1, GO! カウントダウン
- ヒットリプルエフェクト
- タイマーバー（残り時間可視化）
- コンボマルチプライヤー（x2, x3, x5）
- スコアポップアップ
- アチーブメントポップアップ（PERFECT! / COMBO xN! / NEW RECORD!）
- 次のキューをプロジェクターに表示
"""
import sys
import os
import time
import json
import cv2
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from base_plugin import BasePlugin
from core.action_engine import ActionEngine
from core.audio_manager import AudioManager
from core.gemini_coach import GeminiCoach


# アチーブメントのコンボ閾値
_COMBO_MILESTONES = {5, 10, 20, 30}


class Plugin(BasePlugin):
    name = 'Circuit Training'
    description = '手でタッチ × Gemini コーチ × ゲーミフィケーション'

    def on_start(self):
        self.audio   = AudioManager()
        self.actions = ActionEngine(self.engine)
        self.gemini  = GeminiCoach(self.actions, self.audio)

        # コンボヒット音を接続
        self.actions.on_complete    = self._on_action_complete
        self.actions.on_hit_audio   = self.audio.play_hit

        # ベストスコア・アチーブメント
        self._best_score = 0
        self._achievements: list = []  # [(text, t, color)]

        # カウントダウン管理
        self._phase = 'countdown'         # 'countdown' | 'playing'
        self._countdown_start = time.time()
        self._last_count = -1             # 直前に描画したカウント数

        # Gemini はキューをシードするだけ（start_first はカウントダウン後）
        self._max_actions = 5
        self._game_over = False
        self._game_over_time = None

        self.gemini.start()
        print('[CircuitGame] Started.')

    def on_pose_update(self, pose_data):
        if self._phase != 'playing' or self._game_over:
            return
        self.actions.update(pose_data)

    def on_frame_render(self, canvas):
        if self._phase == 'countdown':
            self._render_countdown(canvas)
        elif self._game_over:
            self._render_game_over(canvas)
        else:
            self.actions.render(canvas)
            self._render_queue(canvas)
            self._render_achievements(canvas)
            self._render_coach_message(canvas)

    # ─── カウントダウン ──────────────────────────────────────────────

    def _render_countdown(self, canvas):
        elapsed = time.time() - self._countdown_start
        h, w = canvas.shape[:2]
        cx, cy = w // 2, h // 2

        if elapsed < 3.0:
            n = 3 - int(elapsed)
            if n != self._last_count:
                self.audio.play_countdown(n)
                self._last_count = n

            # 拡大アニメーション（各秒の始めに大きく出る）
            frac = elapsed - int(elapsed)
            scale = 6.0 - frac * 1.5  # 6.0 → 4.5 に縮む
            colors = {3: (0, 180, 255), 2: (0, 255, 180), 1: (255, 200, 0)}
            color = colors.get(n, (255, 255, 255))
            text = str(n)
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, 8)
            cv2.putText(canvas, text, (cx - tw // 2, cy + th // 2),
                        cv2.FONT_HERSHEY_DUPLEX, scale, color, 8)

        elif elapsed < 4.0:
            if self._last_count != 0:
                self.audio.play_countdown(0)  # GO! 音
                self._last_count = 0
            frac = elapsed - 3.0
            scale = 5.0 + frac * 1.0  # 大きくなる
            color = (0, 255, 100)
            text = 'GO!'
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, 8)
            cv2.putText(canvas, text, (cx - tw // 2, cy + th // 2),
                        cv2.FONT_HERSHEY_DUPLEX, scale, color, 8)
        else:
            self._phase = 'playing'
            self.gemini.start_first()

    # ─── アクション完了コールバック ──────────────────────────────────

    def _on_action_complete(self, result: dict):
        if result.get('completed'):
            self.audio.play_se('complete')
        else:
            self.audio.play_se('timeout')

        self._check_achievements(result)

        if self.actions.completed_actions >= self._max_actions:
            self._game_over = True
            self._game_over_time = time.time()
            self.audio.play_se('record')
            return

        self.gemini.on_action_complete(result)

    # ─── アチーブメント ──────────────────────────────────────────────

    def _check_achievements(self, result: dict):
        combo = self.actions.combo

        # PERFECT（タイムアウトなしクリア）
        if result.get('completed'):
            self._add_achievement('PERFECT!', (100, 255, 100))

        # コンボマイルストーン
        if combo in _COMBO_MILESTONES:
            self._add_achievement(f'COMBO  x{combo}!', (0, 255, 200))

        # NEW RECORD
        if self.actions.score > self._best_score and self.actions.score > 0:
            self._best_score = self.actions.score
            self._add_achievement('NEW RECORD!', (255, 220, 0))
            self.audio.play_se('record')

    def _add_achievement(self, text: str, color: tuple):
        self._achievements.append((text, time.time(), color))
        self.audio.play_se('achievement')

    def _render_achievements(self, canvas):
        now = time.time()
        self._achievements = [(t, ts, c) for t, ts, c in self._achievements
                              if now - ts < 2.5]
        h = self.engine.proj_h
        cx = self.engine.proj_w // 2

        for i, (text, ts, color) in enumerate(self._achievements):
            age = now - ts
            # 1.5s 表示 → 1.0s でフェードアウト
            alpha = 1.0 if age < 1.5 else max(0.0, 1.0 - (age - 1.5) / 1.0)
            oy = i * 70
            cy = h // 3 - oy

            fade = tuple(int(c * alpha) for c in color)
            (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 2.2, 3)
            # 影
            cv2.putText(canvas, text, (cx - tw // 2 + 3, cy + 3),
                        cv2.FONT_HERSHEY_DUPLEX, 2.2, (0, 0, 0), 4)
            cv2.putText(canvas, text, (cx - tw // 2, cy),
                        cv2.FONT_HERSHEY_DUPLEX, 2.2, fade, 3)

    # ─── ゲームオーバー画面 ───────────────────────────────────────────

    def _render_game_over(self, canvas):
        age = time.time() - self._game_over_time
        alpha = min(1.0, age / 0.8)  # フェードイン

        w, h = self.engine.proj_w, self.engine.proj_h
        cx, cy = w // 2, h // 2

        # 暗幕
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.7 * alpha, canvas, 1 - 0.7 * alpha, 0, canvas)

        def put(text, y, scale, color, thick=3):
            (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, thick)
            x = cx - tw // 2
            faded = tuple(int(c * alpha) for c in color)
            cv2.putText(canvas, text, (x + 3, y + 3), cv2.FONT_HERSHEY_DUPLEX, scale, (0,0,0), thick + 2)
            cv2.putText(canvas, text, (x, y),          cv2.FONT_HERSHEY_DUPLEX, scale, faded,   thick)

        put('GAME CLEAR!',              cy - 120, 3.5, (0, 255, 150))
        put(f'SCORE  {self.actions.score}', cy - 20,  2.5, (255, 255, 100))
        put(f'BEST COMBO  x{self.actions.best_combo}', cy + 60,  1.8, (0, 200, 255))
        success = self.actions.completed_actions
        put(f'CLEARED  {success} / {self._max_actions}', cy + 120, 1.5, (200, 200, 200))

    # ─── コーチメッセージ ─────────────────────────────────────────────

    def _render_coach_message(self, canvas):
        msg = self.gemini.coach_message
        if not msg:
            return
        age = time.time() - self.gemini.coach_message_time
        duration = 5.0
        if age > duration:
            return

        # フェードイン 0.3s → 表示 → フェードアウト 1.2s
        if age < 0.3:
            alpha = age / 0.3
        elif age > duration - 1.2:
            alpha = max(0.0, (duration - age) / 1.2)
        else:
            alpha = 1.0

        cx = self.engine.proj_w // 2
        cy = 80  # 画面上部（タイマーバーの下）

        scale = 2.0
        thickness = 4
        color  = tuple(int(c * alpha) for c in (0, 230, 255))
        shadow = tuple(int(c * alpha) for c in (0, 0, 0))

        (tw, th), _ = cv2.getTextSize(msg, cv2.FONT_HERSHEY_DUPLEX, scale, thickness)
        x = cx - tw // 2

        # 背景帯
        pad = 16
        overlay = canvas.copy()
        cv2.rectangle(overlay, (x - pad, cy - th - pad), (x + tw + pad, cy + pad),
                      (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.45 * alpha, canvas, 1 - 0.45 * alpha, 0, canvas)

        # 影 + 本文
        cv2.putText(canvas, msg, (x + 3, cy + 3), cv2.FONT_HERSHEY_DUPLEX, scale, shadow, thickness + 2)
        cv2.putText(canvas, msg, (x, cy),          cv2.FONT_HERSHEY_DUPLEX, scale, color,  thickness)

        # LLM タスク情報（コーチメッセージの下）
        tasks = self.gemini.coach_tasks
        if tasks:
            task_str = 'LLM: add_task ' + json.dumps(tasks, ensure_ascii=False)
            task_color = tuple(int(c * alpha) for c in (160, 160, 160))
            (tw2, _), _ = cv2.getTextSize(task_str, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            tx = cx - tw2 // 2
            cv2.putText(canvas, task_str, (tx, cy + 36),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, task_color, 1)

    # ─── キュー表示 ──────────────────────────────────────────────────

    def _render_queue(self, canvas):
        with self.gemini._queue_lock:
            tasks = list(self.gemini._task_queue)

        if not tasks:
            return

        x, y = self.engine.proj_w - 290, 20
        cv2.putText(canvas, 'NEXT', (x, y + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (160, 160, 160), 1)

        diff_color = {'easy': (0, 220, 80), 'normal': (0, 180, 255), 'hard': (0, 80, 255)}
        for i, task in enumerate(tasks[:4]):
            diff  = task.get('difficulty', 'normal')
            color = diff_color.get(diff, (200, 200, 200))
            label = f"{i+1}. {task.get('count','?')}回  {task.get('timeout','?')}s  [{diff}]"
            cv2.putText(canvas, label, (x, y + 48 + i * 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1)

    # ─── 終了 ─────────────────────────────────────────────────────────

    def on_end(self):
        self.gemini.stop()
        print(f'[CircuitGame] End — score: {self.actions.score}  best_combo: {self.actions.best_combo}')
