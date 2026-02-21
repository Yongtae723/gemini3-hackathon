"""
FitProjection Core Engine
"""
import importlib
import os
import sys
import time
import threading
from dataclasses import dataclass, field
from typing import Optional
import cv2
import numpy as np


@dataclass
class PoseData:
    """MediaPipe pose landmarks wrapped in a usable format"""
    landmarks: dict  # name -> (x, y, z, visibility)
    timestamp: float
    events: list = field(default_factory=list)  # e.g. ['ground_touch_left', 'squat_bottom']


class Engine:
    def __init__(self, config: dict):
        self.config = config
        self.running = False
        self.plugins = []
        self.homography = None  # camera -> projector transform
        self.canvas = None  # numpy array for projection
        self.proj_w = config.get("projector_width", 1280)
        self.proj_h = config.get("projector_height", 720)
        self.window_name = config.get("window_name", "PROJECTOR")

        self._init_pose()
        self._init_hand()
        self._init_audio()
        self._load_plugins()
        self.room = None    # populated after calibration
        self.stereo = None  # populated if second camera available
        self.zone_homographies = {}  # zone_name -> H (compute_zone_homographies後に設定)

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def _init_pose(self):
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        model_path = os.path.join(os.path.dirname(__file__), "pose_landmarker.task")
        options = vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO,
            min_pose_detection_confidence=0.6,
            min_pose_presence_confidence=0.6,
            min_tracking_confidence=0.6,
        )
        self.pose = vision.PoseLandmarker.create_from_options(options)
        self._prev_events = set()
        self._frame_timestamp = 0

    def _init_hand(self):
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        model_path = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")
        if not os.path.exists(model_path):
            print("[Hand] hand_landmarker.task not found. Gesture mode disabled.")
            print("[Hand] Download from: https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker")
            self.hand = None
            return

        options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.hand = vision.HandLandmarker.create_from_options(options)
        self._hand_timestamp = 0

    def _init_audio(self):
        try:
            import pygame
            pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=512)
            self.pygame = pygame
            self.audio_ok = True
        except Exception as e:
            print(f"[Audio] pygame not available: {e}")
            self.audio_ok = False

    def _load_plugins(self):
        plugin_dir = os.path.join(os.path.dirname(__file__), "plugins")
        plugin_dir = os.path.abspath(plugin_dir)
        for fname in sorted(os.listdir(plugin_dir)):
            if fname.endswith(".py") and not fname.startswith("_"):
                mod_name = fname[:-3]
                spec = importlib.util.spec_from_file_location(
                    mod_name, os.path.join(plugin_dir, fname)
                )
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                if hasattr(mod, "Plugin"):
                    p = mod.Plugin(self)
                    self.plugins.append(p)
                    print(f"[Plugin] Loaded: {p.name}")

    # ------------------------------------------------------------------
    # Calibration
    # ------------------------------------------------------------------

    def _wait_for_calibrate_key(self, cap):
        """ターミナルで 's' を入力するまでカメラプレビューを表示して待機"""
        print("\n[Calibration] 準備ができたらターミナルで 's' + Enter を押してください...", flush=True)

        start_event = threading.Event()

        def listen():
            while not start_event.is_set():
                line = sys.stdin.readline().strip().lower()
                if line == "s":
                    start_event.set()

        t = threading.Thread(target=listen, daemon=True)
        t.start()

        cv2.namedWindow("CAMERA - 's' + Enter でキャリブレーション開始")
        while not start_event.is_set():
            ret, frame = cap.read()
            if ret:
                cv2.putText(frame, "Terminal: 's' + Enter to start calibration",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.imshow("CAMERA - 's' + Enter でキャリブレーション開始", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cv2.destroyWindow("CAMERA - 's' + Enter でキャリブレーション開始")
        print("[Calibration] 開始!", flush=True)

    def calibrate(self, cap):
        """ArUco自動キャリブレーション（失敗時は手動フォールバック）"""
        print("\n=== CALIBRATION ===")

        try:
            if self._calibrate_aruco(cap):
                print("[Calibration] ArUco自動キャリブレーション成功 ✓")
                return True
        except Exception as e:
            print(f"[Calibration] ArUcoエラー: {e}")

        print("[Calibration] ArUco検出できず。手動モードに切り替え...")
        return self._calibrate_manual(cap)

    def _calibrate_aruco(self, cap):
        """ArUcoグリッドを使った自動キャリブレーション"""
        print("[Calibration] ArUco自動キャリブレーションを試みます...", flush=True)

        COLS, ROWS = 6, 4
        aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
        detector_params = cv2.aruco.DetectorParameters()
        # プロジェクター投影は低コントラストなので検出パラメータを緩める
        detector_params.adaptiveThreshWinSizeMin = 5
        detector_params.adaptiveThreshWinSizeMax = 30
        detector_params.adaptiveThreshWinSizeStep = 5
        detector_params.adaptiveThreshConstant = 3
        detector_params.minMarkerPerimeterRate = 0.02
        detector_params.maxMarkerPerimeterRate = 4.0
        detector_params.polygonalApproxAccuracyRate = 0.05
        detector_params.minOtsuStdDev = 3.0
        aruco_detector = cv2.aruco.ArucoDetector(aruco_dict, detector_params)

        # マーカーサイズ計算（白余白込みでセルに収める）
        cell_w = self.proj_w // COLS
        cell_h = self.proj_h // ROWS
        PADDING = 20  # マーカー周囲の白余白（検出に必須）
        marker_size = min(cell_w, cell_h) - PADDING * 2 - 20
        marker_size = max(marker_size, 80)

        # ArUcoグリッド画像を生成し、ID→プロジェクター座標の対応表を作成
        grid = np.zeros((self.proj_h, self.proj_w, 3), dtype=np.uint8)
        self.aruco_grid_info = {}  # dict[int, (px, py)]

        marker_id = 0
        for row in range(ROWS):
            for col in range(COLS):
                cx = col * cell_w + cell_w // 2
                cy = row * cell_h + cell_h // 2

                # マーカー生成
                marker_img = cv2.aruco.generateImageMarker(aruco_dict, marker_id, marker_size)

                # 白余白を追加（ArUco検出には周囲の白が必要）
                padded_size = marker_size + PADDING * 2
                padded = np.ones((padded_size, padded_size), dtype=np.uint8) * 255
                padded[PADDING:PADDING+marker_size, PADDING:PADDING+marker_size] = marker_img

                x0 = cx - padded_size // 2
                y0 = cy - padded_size // 2
                padded_bgr = cv2.cvtColor(padded, cv2.COLOR_GRAY2BGR)
                grid[y0:y0+padded_size, x0:x0+padded_size] = padded_bgr
                self.aruco_grid_info[marker_id] = (cx, cy)
                marker_id += 1

        print(f"[Calibration] ArUcoグリッド: {COLS}x{ROWS}={marker_id}個, サイズ={marker_size}px", flush=True)

        # プロジェクターに表示
        cv2.imshow(self.window_name, grid)
        cv2.waitKey(500)

        # カメラで検出ループ
        cam_pts = []
        proj_pts = []
        detected_ids = set()

        required = int(marker_id * 0.8)  # 80%検出で完了
        print(f"[Calibration] ArUcoマーカーを検出中... {required}/{marker_id}個で完了 ('q'でスキップ)", flush=True)
        cv2.namedWindow("CAMERA - ArUco Scan")
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        start_time = time.time()
        TIMEOUT = 60  # 60秒タイムアウト

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            # コントラスト強調してから検出（プロジェクター投影対策）
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            enhanced = clahe.apply(gray)
            corners, ids, _ = aruco_detector.detectMarkers(enhanced)
            display = frame.copy()

            if ids is not None:
                for i, mid in enumerate(ids.flatten()):
                    if mid in self.aruco_grid_info and mid not in detected_ids:
                        center = corners[i][0].mean(axis=0)
                        cam_pts.append(center)
                        proj_pts.append(self.aruco_grid_info[mid])
                        detected_ids.add(mid)
                        print(f"  検出: ID={mid} -> カメラ({center[0]:.0f},{center[1]:.0f}) プロジェクター{self.aruco_grid_info[mid]}", flush=True)

                cv2.aruco.drawDetectedMarkers(display, corners, ids)

            elapsed = int(time.time() - start_time)
            status = f"ArUco: {len(cam_pts)}/{required} ({elapsed}s/{TIMEOUT}s) | 'q'=skip"
            cv2.putText(display, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("CAMERA - ArUco Scan", display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                print("[Calibration] ユーザーがスキップ", flush=True)
                break
            if len(cam_pts) >= required:
                print(f"[Calibration] {len(cam_pts)}/{marker_id}個検出完了! (80%達成)", flush=True)
                self._last_calib_frame = frame  # ArUco成功フレームを保存
                cv2.waitKey(500)
                break
            if time.time() - start_time > TIMEOUT:
                print(f"[Calibration] タイムアウト ({TIMEOUT}秒). {len(cam_pts)}個検出.", flush=True)
                break

        cv2.destroyWindow("CAMERA - ArUco Scan")

        if len(cam_pts) >= 4:
            cam_arr = np.array(cam_pts, dtype=np.float32)
            proj_arr = np.array(proj_pts, dtype=np.float32)
            self.homography, _ = cv2.findHomography(cam_arr, proj_arr, cv2.RANSAC, 5.0)
            self._calib_cam_pts = cam_arr   # ゾーン別H計算のために保存
            self._calib_proj_pts = proj_arr
            print(f"[Calibration] {len(cam_pts)}点でホモグラフィー計算完了 ✓")

            # 成功表示をプロジェクターに出す
            success = np.zeros((self.proj_h, self.proj_w, 3), dtype=np.uint8)
            cv2.putText(success, "Calibration Complete!", (self.proj_w//2 - 320, self.proj_h//2 - 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 4)
            cv2.putText(success, f"{len(cam_pts)} markers detected", (self.proj_w//2 - 220, self.proj_h//2 + 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
            cv2.imshow(self.window_name, success)
            cv2.waitKey(2000)
            return True

        return False

    def _calibrate_manual(self, cap):
        """手動キャリブレーション: 4点クリック"""
        print("Step 1: Project marker pattern onto your floor/wall.")
        print("Step 2: In the camera window, click the 4 markers IN ORDER (TL, TR, BR, BL)")
        print("Press 'r' to reset clicks, 'c' to confirm.\n")

        pad = 50
        proj_pts = np.array([
            [pad, pad],
            [self.proj_w - pad, pad],
            [self.proj_w - pad, self.proj_h - pad],
            [pad, self.proj_h - pad],
        ], dtype=np.float32)

        marker_canvas = np.zeros((self.proj_h, self.proj_w, 3), dtype=np.uint8)
        for pt in proj_pts:
            cv2.circle(marker_canvas, tuple(pt.astype(int)), 20, (0, 255, 0), -1)
            cv2.circle(marker_canvas, tuple(pt.astype(int)), 22, (255, 255, 255), 2)
        labels = ["TL", "TR", "BR", "BL"]
        for pt, label in zip(proj_pts, labels):
            cv2.putText(marker_canvas, label, (int(pt[0]) + 25, int(pt[1]) + 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
        cv2.imshow(self.window_name, marker_canvas)

        cam_pts = []

        def on_click(event, x, y, flags, param):
            if event == cv2.EVENT_LBUTTONDOWN and len(cam_pts) < 4:
                cam_pts.append([x, y])
                print(f"  Clicked {labels[len(cam_pts)-1]}: ({x}, {y})")

        cv2.namedWindow("CAMERA - Click markers")
        cv2.setMouseCallback("CAMERA - Click markers", on_click)

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            display = frame.copy()
            for i, pt in enumerate(cam_pts):
                cv2.circle(display, tuple(pt), 8, (0, 255, 0), -1)
                cv2.putText(display, labels[i], (pt[0]+10, pt[1]),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            remaining = 4 - len(cam_pts)
            cv2.putText(display, f"Click {remaining} more points (r=reset, c=confirm)",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.imshow("CAMERA - Click markers", display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('r'):
                cam_pts.clear()
                print("  Reset.")
            elif key == ord('c') and len(cam_pts) == 4:
                break
            elif key == ord('q'):
                break

        cv2.destroyWindow("CAMERA - Click markers")

        if len(cam_pts) == 4:
            cam_arr = np.array(cam_pts, dtype=np.float32)
            self.homography, _ = cv2.findHomography(cam_arr, proj_pts)
            print("[Calibration] Homography computed ✓")
            return True
        else:
            print("[Calibration] Aborted. Using identity (no transform).")
            self.homography = np.eye(3, dtype=np.float32)
            return False

    # ------------------------------------------------------------------
    # Pose helpers
    # ------------------------------------------------------------------

    LANDMARK_NAMES = [
        "nose", "left_eye_inner", "left_eye", "left_eye_outer",
        "right_eye_inner", "right_eye", "right_eye_outer",
        "left_ear", "right_ear", "mouth_left", "mouth_right",
        "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
        "left_wrist", "right_wrist", "left_pinky", "right_pinky",
        "left_index", "right_index", "left_thumb", "right_thumb",
        "left_hip", "right_hip", "left_knee", "right_knee",
        "left_ankle", "right_ankle", "left_heel", "right_heel",
        "left_foot_index", "right_foot_index",
    ]

    def _parse_landmarks(self, results, frame_h, frame_w):
        lm = {}
        if results.pose_landmarks and len(results.pose_landmarks) > 0:
            landmarks = results.pose_landmarks[0]
            for i, name in enumerate(self.LANDMARK_NAMES):
                if i < len(landmarks):
                    l = landmarks[i]
                    lm[name] = (l.x * frame_w, l.y * frame_h, l.z, l.visibility)
        return lm

    def _detect_events(self, lm: dict) -> list:
        """Detect high-level gesture events from landmarks"""
        events = []
        if not lm:
            return events

        floor_y = max(lm.get("left_ankle", (0,0,0,0))[1],
                      lm.get("right_ankle", (0,0,0,0))[1])
        thresh = 30  # pixels above floor

        def near_floor(name):
            if name in lm and lm[name][3] > 0.5:
                return abs(lm[name][1] - floor_y) < thresh
            return False

        if near_floor("left_foot_index") or near_floor("left_heel"):
            events.append("ground_touch_left")
        if near_floor("right_foot_index") or near_floor("right_heel"):
            events.append("ground_touch_right")

        # Squat detection: hip below knee level
        left_hip_y = lm.get("left_hip", (0, 0, 0, 0))[1]
        left_knee_y = lm.get("left_knee", (0, 1e9, 0, 0))[1]
        if left_hip_y > left_knee_y * 0.95:
            events.append("squat_bottom")

        # Hands above head
        nose_y = lm.get("nose", (0, 0, 0, 0))[1]
        lw_y = lm.get("left_wrist", (0, 1e9, 0, 0))[1]
        rw_y = lm.get("right_wrist", (0, 1e9, 0, 0))[1]
        if lw_y < nose_y and rw_y < nose_y:
            events.append("hands_above_head")

        # Jump: both ankles high up (well above floor)
        la_y = lm.get("left_ankle", (0, floor_y, 0, 0))[1]
        ra_y = lm.get("right_ankle", (0, floor_y, 0, 0))[1]
        if floor_y - la_y > 40 and floor_y - ra_y > 40:
            events.append("jump_peak")

        return events

    def compute_zone_homographies(self):
        """
        room_scanner の masks_proj を使い、ゾーン別ホモグラフィを計算。
        _calibrate_aruco 後かつ room scan 後に呼ぶ。
        """
        self.zone_homographies = {}

        if not hasattr(self, '_calib_cam_pts') or self.room is None:
            print("[ZoneH] キャリブ点またはルームスキャンがありません。スキップ。")
            return

        cam_pts = self._calib_cam_pts
        proj_pts = self._calib_proj_pts

        for zone, mask in self.room.masks_proj.items():
            if mask is None or mask.sum() == 0:
                continue

            indices = []
            for i, (px, py) in enumerate(proj_pts):
                px_i, py_i = int(px), int(py)
                if 0 <= py_i < mask.shape[0] and 0 <= px_i < mask.shape[1]:
                    if mask[py_i, px_i] > 0:
                        indices.append(i)

            if len(indices) < 4:
                print(f"[ZoneH] {zone}: 点数不足({len(indices)}点) → グローバルHを使用")
                continue

            c_pts = cam_pts[indices]
            p_pts = proj_pts[indices]
            H, mask_ransac = cv2.findHomography(c_pts, p_pts, cv2.RANSAC, 5.0)
            if H is not None:
                inliers = int(mask_ransac.sum()) if mask_ransac is not None else len(indices)
                self.zone_homographies[zone] = H
                print(f"[ZoneH] {zone}: H計算完了 ({inliers}/{len(indices)}点使用)")
            else:
                print(f"[ZoneH] {zone}: H計算失敗 → グローバルHを使用")

    def cam_to_proj(self, x, y):
        """Transform camera pixel coordinate to projector coordinate"""
        if self.homography is None:
            return int(x), int(y)

        pt = np.array([[[x, y]]], dtype=np.float32)

        # ゾーン別Hがなければグローバルで終了
        if not self.zone_homographies:
            out = cv2.perspectiveTransform(pt, self.homography)
            return int(out[0][0][0]), int(out[0][0][1])

        # グローバルHで概算プロジェクター座標を取得
        approx = cv2.perspectiveTransform(pt, self.homography)
        approx_px = int(approx[0][0][0])
        approx_py = int(approx[0][0][1])

        # どのゾーンに属するか確認（masks_projで判定）
        if self.room is not None:
            for zone, H_zone in self.zone_homographies.items():
                mask = self.room.masks_proj.get(zone)
                if mask is None:
                    continue
                if (0 <= approx_py < mask.shape[0] and
                        0 <= approx_px < mask.shape[1] and
                        mask[approx_py, approx_px] > 0):
                    out = cv2.perspectiveTransform(pt, H_zone)
                    return int(out[0][0][0]), int(out[0][0][1])

        # ゾーン外またはマスク未定義 → グローバルHの概算値を返す
        return approx_px, approx_py

    # ------------------------------------------------------------------
    # Hand gesture helpers
    # ------------------------------------------------------------------

    def _detect_hand_gesture(self, hand_landmarks):
        """手のジェスチャーを検出: 'fist' (拳) で決定、それ以外は指先位置"""
        if not hand_landmarks or len(hand_landmarks) == 0:
            return None, None

        # 人差し指先 (INDEX_FINGER_TIP = 8)
        index_tip = hand_landmarks[0][8]
        # 中指先 (MIDDLE_FINGER_TIP = 12)
        middle_tip = hand_landmarks[0][12]
        # 手首 (WRIST = 0)
        wrist = hand_landmarks[0][0]

        # 拳の判定: 指先が手首に近いかどうか
        index_dist = ((index_tip.x - wrist.x)**2 + (index_tip.y - wrist.y)**2)**0.5
        middle_dist = ((middle_tip.x - wrist.x)**2 + (middle_tip.y - wrist.y)**2)**0.5

        # 両方の指が手首に近い（拳）
        if index_dist < 0.15 and middle_dist < 0.15:
            return 'fist', (index_tip.x, index_tip.y)

        return 'point', (index_tip.x, index_tip.y)

    def _gesture_continue(self, cap):
        """キャリブレーション成功後にジェスチャーで「進む」ボタンを押す"""
        print("\n[Gesture Mode] 手で「画像生成に進む」ボタンを押してください")
        print("  - 拳（握る）で決定")
        print("  - 'q'で終了\n")

        frame_h, frame_w = None, None
        confirm_counter = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_h, frame_w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # 手の検出
            gesture = None
            hand_results = None
            if self.hand is not None:
                import mediapipe as mp
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                self._hand_timestamp += 33
                hand_results = self.hand.detect_for_video(mp_image, self._hand_timestamp)

                if hand_results.hand_landmarks:
                    gesture, hand_pos = self._detect_hand_gesture(hand_results.hand_landmarks)

            # キャンバス作成
            self.canvas = np.zeros((self.proj_h, self.proj_w, 3), dtype=np.uint8)

            # 「画像生成に進む」ボタン
            btn_w, btn_h = 400, 120
            btn_x = (self.proj_w - btn_w) // 2
            btn_y = (self.proj_h - btn_h) // 2

            # ボタン色（拳を握っていると緑、そうでなければシアン）
            btn_color = (0, 255, 100) if gesture == 'fist' else (0, 200, 200)
            cv2.rectangle(self.canvas, (btn_x, btn_y), (btn_x + btn_w, btn_y + btn_h),
                        btn_color, -1)
            cv2.rectangle(self.canvas, (btn_x, btn_y), (btn_x + btn_w, btn_y + btn_h),
                        (255, 255, 255), 3)

            # ボタンテキスト
            text = "画像生成に進む"
            text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1.5, 2)[0]
            text_x = btn_x + (btn_w - text_size[0]) // 2
            text_y = btn_y + (btn_h + text_size[1]) // 2
            cv2.putText(self.canvas, text, (text_x, text_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 2)

            # 手の輪郭を表示
            if self.hand is not None and hand_results and hand_results.hand_landmarks:
                landmarks = hand_results.hand_landmarks[0]
                points = []
                for lm in landmarks:
                    px, py = self.cam_to_proj(lm.x * frame_w, lm.y * frame_h)
                    points.append((px, py))

                if len(points) > 4:
                    cv2.polylines(self.canvas, [np.array(points, np.int32)],
                                True, (255, 200, 100), 2)

            # 決定インジケーター
            if gesture == 'fist':
                confirm_counter += 1
                confirm_progress = min(confirm_counter / 30, 1.0)
                cv2.circle(self.canvas, (self.proj_w - 80, 80), 60,
                          (0, int(255 * confirm_progress), 0), -1)
                cv2.putText(self.canvas, f"{int(confirm_progress * 100)}%",
                           (self.proj_w - 110, 85),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

                # 30フレーム（約1秒）握り続けたら決定
                if confirm_counter >= 30:
                    print("[Gesture Mode] 画像生成を開始します...")
                    return
            else:
                confirm_counter = 0

            cv2.imshow(self.window_name, self.canvas)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                return

    # ------------------------------------------------------------------
    # Projection helpers (called by plugins)
    # ------------------------------------------------------------------

    def draw_circle(self, cam_x, cam_y, radius, color, thickness=-1):
        if self.canvas is None:
            return
        px, py = self.cam_to_proj(cam_x, cam_y)
        cv2.circle(self.canvas, (px, py), radius, color, thickness)

    def draw_text(self, text, cam_x, cam_y, scale=1.0, color=(255,255,255), thickness=2):
        if self.canvas is None:
            return
        px, py = self.cam_to_proj(cam_x, cam_y)
        cv2.putText(self.canvas, text, (px, py),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness)

    def draw_rect(self, cam_x1, cam_y1, cam_x2, cam_y2, color, thickness=-1):
        if self.canvas is None:
            return
        p1 = self.cam_to_proj(cam_x1, cam_y1)
        p2 = self.cam_to_proj(cam_x2, cam_y2)
        cv2.rectangle(self.canvas, p1, p2, color, thickness)

    # ------------------------------------------------------------------
    # Audio helpers (called by plugins)
    # ------------------------------------------------------------------

    def play_sound(self, path: str, volume: float = 1.0):
        if not self.audio_ok:
            return
        try:
            sound = self.pygame.mixer.Sound(path)
            sound.set_volume(volume)
            sound.play()
        except Exception as e:
            print(f"[Audio] {e}")

    def play_beep(self, freq=440, duration_ms=100, volume=0.5):
        """Generate a simple beep without a file"""
        if not self.audio_ok:
            return
        sample_rate = 44100
        n = int(sample_rate * duration_ms / 1000)
        t = np.linspace(0, duration_ms/1000, n, False)
        wave = (np.sin(2 * np.pi * freq * t) * 32767 * volume).astype(np.int16)
        stereo = np.column_stack([wave, wave])
        sound = self.pygame.sndarray.make_sound(stereo)
        sound.play()

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self):
        cap = cv2.VideoCapture(self.config.get("camera_index", 0))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        # セカンドカメラ（ステレオ用）
        cap_b = None
        cam_b_idx = self.config.get("camera_index_b", None)
        if cam_b_idx is not None:
            cap_b = cv2.VideoCapture(cam_b_idx)
            cap_b.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap_b.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            print(f"[Engine] セカンドカメラ検出: index={cam_b_idx}")

        # Full-screen projector window (move to second display)
        cv2.namedWindow(self.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.window_name, self.proj_w, self.proj_h)
        # セカンドディスプレイに移動してからフルスクリーン
        proj_x = self.config.get("projector_x", 1280)
        proj_y = self.config.get("projector_y", 0)
        cv2.moveWindow(self.window_name, proj_x, proj_y)
        cv2.setWindowProperty(self.window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

        # ウィンドウが確実に描画されるまで待つ
        blank = np.zeros((self.proj_h, self.proj_w, 3), dtype=np.uint8)
        cv2.imshow(self.window_name, blank)
        cv2.waitKey(500)

        # Calibrate（--wait でターミナルの 's' 入力待ちモード）
        if self.config.get("calibrate_wait_key", False):
            self._wait_for_calibrate_key(cap)
        self.calibrate(cap)


        # ステレオキャリブレーション（セカンドカメラがあれば）
        if cap_b is not None:
            from stereo_calibrator import StereoCalibrator
            self.stereo = StereoCalibrator(self)
            self.stereo.run(cap, cap_b)

        # Room scan (once) — キャリブレーション中の最後フレームを再利用
        from room_scanner import RoomScanner
        self.room = RoomScanner(self)
        frame_scan = getattr(self, '_last_calib_frame', None)
        if frame_scan is None:
            ret, frame_scan = cap.read()
            if not ret:
                print("[Engine] Could not capture frame for room scan.")
                frame_scan = None
        else:
            print("[Engine] キャリブレーション直後のフレームを使用")
        if frame_scan is not None:
            self.room.scan(cap, frame_scan)
            self.compute_zone_homographies()

        # Choose plugin
        print("\nAvailable games:")
        for i, p in enumerate(self.plugins):
            print(f"  [{i}] {p.name} - {p.description}")

        # config でゲームを指定、なければデフォルト0番
        game_idx = self.config.get("game_index", 0)
        if game_idx < len(self.plugins):
            active = self.plugins[game_idx]
        else:
            active = self.plugins[0]
        print(f"Selected: {active.name}")

        active.on_start()
        self.running = True
        frame_h, frame_w = None, None

        print("\n[Engine] Starting game loop. Press 'q' to quit.\n")

        while self.running:
            ret, frame = cap.read()
            if not ret:
                break
            frame_b = None
            if cap_b is not None:
                ret_b, frame_b = cap_b.read()
                if not ret_b:
                    frame_b = None

            frame_h, frame_w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # 新しい MediaPipe API: mp.Image を使う
            import mediapipe as mp
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            self._frame_timestamp += 33  # ~30fps
            results = self.pose.detect_for_video(mp_image, self._frame_timestamp)

            lm = self._parse_landmarks(results, frame_h, frame_w)
            events = self._detect_events(lm)
            pose_data = PoseData(landmarks=lm, timestamp=time.time(), events=events)
            self._frame_b = frame_b  # プラグインからself.engine._frame_bで参照可能

            # Fresh canvas each frame — 背景画像があればベースにする
            if self.room is not None and self.room.background_image is not None:
                self.canvas = self.room.background_image.copy()
            else:
                self.canvas = np.zeros((self.proj_h, self.proj_w, 3), dtype=np.uint8)

            active.on_pose_update(pose_data)
            active.on_frame_render(self.canvas)

            cv2.imshow(self.window_name, self.canvas)


            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                self.running = False

        active.on_end()
        cap.release()
        if cap_b is not None:
            cap_b.release()
        cv2.destroyAllWindows()
