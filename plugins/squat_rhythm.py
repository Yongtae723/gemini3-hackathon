"""
Squat Rhythm Game
Squat in time with the beat. Miss = combo reset. Stay in the zone!
"""
import time
import numpy as np
from base_plugin import BasePlugin


class Plugin(BasePlugin):
    name = "Squat Rhythm"
    description = "Squat on the beat! Combo multiplier grows with each hit."

    BPM = 80
    WINDOW = 0.35  # seconds window to count as on-beat

    def on_start(self):
        self.beat_interval = 60.0 / self.BPM
        self.start_time = time.time()
        self.score = 0
        self.combo = 0
        self.last_beat = self.start_time
        self.squat_state = False       # currently in squat?
        self.squat_triggered = False   # already scored this squat?
        self.beat_flash = 0.0          # timestamp of last beat
        self.hit_flash = 0.0
        self.miss_flash = 0.0
        self.duration = 90
        print("[Squat Rhythm] Squat on the beat!")

    def on_pose_update(self, pose_data):
        now = time.time()
        events = pose_data.events

        # Beat metronome
        if now - self.last_beat >= self.beat_interval:
            self.last_beat = now
            self.beat_flash = now
            self.engine.play_beep(freq=660 if (int((now - self.start_time) / self.beat_interval) % 4 == 0) else 440,
                                   duration_ms=60, volume=0.5)
            self.squat_triggered = False  # new beat window

        in_squat = "squat_bottom" in events

        # Detect squat entry
        if in_squat and not self.squat_state:
            self.squat_state = True
            # Check if on beat
            beat_phase = (now - self.last_beat)
            if beat_phase < self.WINDOW or (self.beat_interval - beat_phase) < self.WINDOW:
                if not self.squat_triggered:
                    self.squat_triggered = True
                    self.combo += 1
                    self.score += 10 * max(1, self.combo)
                    self.hit_flash = now
                    freq = 400 + self.combo * 30
                    self.engine.play_beep(freq=min(freq, 900), duration_ms=80, volume=0.8)
            else:
                self.combo = 0
                self.miss_flash = now
                self.engine.play_beep(freq=150, duration_ms=150, volume=0.5)

        if not in_squat:
            self.squat_state = False

    def on_frame_render(self, canvas):
        import cv2
        now = time.time()
        w, h = self.engine.proj_w, self.engine.proj_h
        elapsed = now - self.start_time
        remaining = max(0, self.duration - elapsed)

        # Beat pulse background ring
        beat_age = now - self.beat_flash
        if beat_age < 0.3:
            alpha = int(200 * (1 - beat_age / 0.3))
            r = int(w * 0.3 * (beat_age / 0.3))
            cv2.circle(canvas, (w//2, h//2), r, (alpha//2, alpha//2, alpha), 3)

        # Center zone indicator
        zone_color = (0, 255, 100)
        if now - self.hit_flash < 0.3:
            zone_color = (0, 255, 255)
        elif now - self.miss_flash < 0.3:
            zone_color = (0, 50, 255)

        # Beat progress arc
        beat_phase = (now - self.last_beat) / self.beat_interval
        angle = int(360 * beat_phase)
        cv2.ellipse(canvas, (w//2, h//2), (120, 120), -90, 0, angle, (80, 80, 200), 8)
        cv2.circle(canvas, (w//2, h//2), 100, zone_color, -1)
        cv2.putText(canvas, "SQUAT", (w//2 - 55, h//2 + 15),
                    cv2.FONT_HERSHEY_DUPLEX, 1.2, (0, 0, 0), 2)

        # Hit flash
        if now - self.hit_flash < 0.25:
            cv2.putText(canvas, "HIT!", (w//2 - 40, h//2 - 140),
                        cv2.FONT_HERSHEY_DUPLEX, 2.0, (0, 255, 200), 3)

        # HUD
        cv2.putText(canvas, f"SCORE: {self.score}", (20, 50),
                    cv2.FONT_HERSHEY_DUPLEX, 1.3, (255, 255, 100), 2)
        if self.combo > 1:
            cv2.putText(canvas, f"x{self.combo}", (20, 90),
                        cv2.FONT_HERSHEY_DUPLEX, 1.0, (0, 255, 200), 2)
        cv2.putText(canvas, f"{int(remaining)}s", (w - 120, 50),
                    cv2.FONT_HERSHEY_DUPLEX, 1.3, (0, 255, 0) if remaining > 20 else (0, 100, 255), 2)

        # BPM indicator
        cv2.putText(canvas, f"{self.BPM} BPM", (w//2 - 50, h - 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (150, 150, 150), 1)

        if remaining == 0:
            cv2.putText(canvas, "DONE!", (w//2 - 80, h//2 - 20),
                        cv2.FONT_HERSHEY_DUPLEX, 2.5, (0, 200, 255), 4)

    def on_end(self):
        print(f"[Squat Rhythm] Final score: {self.score}")
