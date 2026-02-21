"""
FitProjection - main entry point
"""
import sys
import os
import argparse

# Allow imports from project root
sys.path.insert(0, os.path.dirname(__file__))

from engine import Engine

CONFIG = {
    "camera_index": 0,        # Main camera
    "camera_index_b": None,   # Second camera for stereo (None to disable)
    "projector_width": 1280,
    "projector_height": 720,
    "projector_x": 3840,      # X position of projector display (3rd display / COS MAX)
    "projector_y": 0,         # Y position of projector display
    "window_name": "COS MAX", # Projector window name
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="FitProjection - ArUco calibration runner")
    parser.add_argument(
        "--wait", "-w",
        action="store_true",
        help="キャリブレーション開始をターミナルの 's' 入力で制御する",
    )
    args = parser.parse_args()

    CONFIG["calibrate_wait_key"] = args.wait

    # BGM をキャリブレーション開始前から再生
    try:
        import pygame
        import glob as _glob
        if not pygame.mixer.get_init():
            pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)
        bgm_candidates = _glob.glob(os.path.join(os.path.dirname(__file__), 'sounds', 'bgm.*'))
        if bgm_candidates:
            pygame.mixer.music.load(bgm_candidates[0])
            pygame.mixer.music.set_volume(0.4)
            pygame.mixer.music.play(-1)
            print(f'[BGM] {bgm_candidates[0]}')
    except Exception as e:
        print(f'[BGM] skip: {e}')

    engine = Engine(CONFIG)
    engine.run()
