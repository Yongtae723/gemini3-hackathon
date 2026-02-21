"""
Ground Tap Game
Targets appear on the floor. Step on them to score!
Beat combos make the music intensity rise.
"""
import random
import time
import numpy as np
from base_plugin import BasePlugin


class Target:
    def __init__(self, x, y, radius=50, lifetime=3.0):
        self.x = x
        self.y = y
        self.radius = radius
        self.lifetime = lifetime
        self.born = time.time()
        self.hit = False
        self.hit_time = None

    @property
    def alive(self):
        return not self.hit and (time.time() - self.born) < self.lifetime

    @property
    def age_ratio(self):
        return (time.time() - self.born) / self.lifetime  # 0 -> 1

    def check_hit(self, foot_x, foot_y):
        if self.hit:
            return False
        dist = ((foot_x - self.x)**2 + (foot_y - self.y)**2) ** 0.5
        if dist < self.radius * 1.3:
            self.hit = True
            self.hit_time = time.time()
            return True
        return False


class Plugin(BasePlugin):
    name = "Ground Tap"
    description = "Step on the glowing circles! Beat the clock for combos."

    FLOOR_ZONE_Y_RATIO = 0.6   # targets appear in lower 40% of frame
    SPAWN_INTERVAL = 2.0
    MAX_TARGETS = 3
    FREQS = [261, 293, 329, 349, 392, 440, 494, 523]  # C major scale

    def on_start(self):
        self.targets = []
        self.score = 0
        self.combo = 0
        self.last_spawn = time.time()
        self.start_time = time.time()
        self.duration = 60  # seconds
        self.freq_idx = 0
        self.hit_flashes = []  # (x, y, born)
        self._hand_proj_pts = []  # 変換後の手の座標（デバッグ表示用）
        print("[Ground Tap] Go! Step on the circles!")

    def on_pose_update(self, pose_data):
        lm = pose_data.landmarks

        # Spawn new targets
        now = time.time()
        if now - self.last_spawn > self.SPAWN_INTERVAL and len(self.targets) < self.MAX_TARGETS:
            self._spawn_target(pose_data)
            self.last_spawn = now

        # Remove expired
        self.targets = [t for t in self.targets if t.alive or (t.hit and now - t.hit_time < 0.4)]

        # Check foot/hand collisions (convert camera coords -> projector coords)
        feet = []
        hand_pts = []
        for name in ["left_foot_index", "right_foot_index", "left_heel", "right_heel",
                     "left_wrist", "right_wrist", "left_index", "right_index"]:
            if name in lm and lm[name][3] > 0.5:
                px, py = self.engine.cam_to_proj(lm[name][0], lm[name][1])
                feet.append((px, py))
                if "wrist" in name or "index" in name:
                    hand_pts.append((px, py, name))
        self._hand_proj_pts = hand_pts

        for target in self.targets:
            if target.hit:
                continue
            for fx, fy in feet:
                if target.check_hit(fx, fy):
                    self.score += 10 * max(1, self.combo)
                    self.combo += 1
                    self.hit_flashes.append((target.x, target.y, time.time()))
                    freq = self.FREQS[self.freq_idx % len(self.FREQS)]
                    self.freq_idx += 1
                    self.engine.play_beep(freq=freq, duration_ms=120, volume=0.7)
                    break

        # Reset combo if a target expired
        expired_this_frame = [t for t in self.targets if not t.alive and not t.hit]
        if expired_this_frame:
            self.combo = 0
            self.freq_idx = 0
            self.engine.play_beep(freq=100, duration_ms=200, volume=0.4)

    def _spawn_target(self, pose_data):
        # Use floor mask from room scanner if available
        room = getattr(self.engine, "room", None)
        if room and room.has_zone("floor"):
            for _ in range(15):
                x, y = room.sample_point("floor", margin=40)
                if all(((x - t.x)**2 + (y - t.y)**2)**0.5 > 120 for t in self.targets):
                    self.targets.append(Target(x, y))
                    return
            x, y = room.sample_point("floor", margin=10)
            self.targets.append(Target(x, y))
            return

        # Fallback: random in lower half
        h = self.engine.proj_h
        w = self.engine.proj_w
        for _ in range(10):
            x = random.randint(100, w - 100)
            y = random.randint(int(h * self.FLOOR_ZONE_Y_RATIO), h - 60)
            if all(((x - t.x)**2 + (y - t.y)**2)**0.5 > 120 for t in self.targets):
                self.targets.append(Target(x, y))
                return
        self.targets.append(Target(random.randint(80, w-80), random.randint(int(h*0.6), h-60)))

    def on_frame_render(self, canvas):
        now = time.time()
        elapsed = now - self.start_time
        remaining = max(0, self.duration - elapsed)

        # Draw targets
        for t in self.targets:
            if t.hit:
                # Expanding ring effect
                age = now - t.hit_time
                r = int(t.radius + age * 150)
                alpha_val = max(0, int(255 * (1 - age / 0.4)))
                cv_color = (0, alpha_val, alpha_val)
                import cv2
                cv2.circle(canvas, (t.x, t.y), r, cv_color, 3)
            elif t.alive:
                ratio = t.age_ratio
                # Color fades from cyan -> red as time runs out
                r = int(255 * ratio)
                g = int(200 * (1 - ratio))
                b = int(50 * (1 - ratio))
                # Pulsing radius
                pulse = int(t.radius + 8 * np.sin(now * 6))
                import cv2
                cv2.circle(canvas, (t.x, t.y), pulse, (b, g, r), -1)
                cv2.circle(canvas, (t.x, t.y), pulse + 4, (255, 255, 255), 2)
                # Timer arc
                angle = int(360 * (1 - ratio))
                cv2.ellipse(canvas, (t.x, t.y), (pulse+10, pulse+10), -90, 0, angle,
                            (100, 100, 255), 3)

        # HUD
        import cv2
        # Score
        cv2.putText(canvas, f"SCORE: {self.score}", (20, 50),
                    cv2.FONT_HERSHEY_DUPLEX, 1.4, (255, 255, 100), 2)
        # Combo
        if self.combo > 1:
            combo_color = (0, 255, 200) if self.combo < 5 else (0, 100, 255)
            cv2.putText(canvas, f"x{self.combo} COMBO!", (20, 95),
                        cv2.FONT_HERSHEY_DUPLEX, 1.0, combo_color, 2)
        # Timer
        timer_color = (0, 255, 0) if remaining > 20 else (0, 100, 255)
        cv2.putText(canvas, f"{int(remaining)}s", (self.engine.proj_w - 120, 50),
                    cv2.FONT_HERSHEY_DUPLEX, 1.4, timer_color, 2)

        # Hand debug overlay (cam_to_proj の補正確認用)
        for px, py, name in getattr(self, '_hand_proj_pts', []):
            is_index = "index" in name
            color = (0, 255, 255) if is_index else (255, 180, 0)  # 人差し指=シアン, 手首=オレンジ
            cv2.circle(canvas, (px, py), 12, color, -1)
            cv2.circle(canvas, (px, py), 14, (255, 255, 255), 2)
            label = "IDX" if is_index else "WRS"
            cv2.putText(canvas, label, (px + 16, py + 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # Game over
        if remaining == 0:
            cv2.putText(canvas, "GAME OVER", (self.engine.proj_w//2 - 150, self.engine.proj_h//2),
                        cv2.FONT_HERSHEY_DUPLEX, 2.5, (0, 50, 255), 4)
            cv2.putText(canvas, f"Final: {self.score}", (self.engine.proj_w//2 - 100, self.engine.proj_h//2 + 70),
                        cv2.FONT_HERSHEY_DUPLEX, 1.5, (255, 255, 255), 2)

    def on_end(self):
        print(f"[Ground Tap] Game over. Final score: {self.score}")
