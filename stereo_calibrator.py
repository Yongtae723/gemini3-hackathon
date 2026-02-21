"""
StereoCalibrator
================
ArUcoグリッドを使ったステレオカメラキャリブレーション。

1回の撮影セッションで以下を同時に解く:
  ① カメラA ↔ プロジェクター のホモグラフィ
  ② カメラB ↔ プロジェクター のホモグラフィ
  ③ カメラA ↔ カメラB のステレオキャリブ（R, T行列）

使い方:
    calibrator = StereoCalibrator(engine)
    calibrator.run(cap_a, cap_b)   # 床・壁・天井の3面で撮影
    depth = calibrator.get_depth(frame_a, frame_b)  # 深度マップ取得
"""

import os
import json
import time
import numpy as np
import cv2


# ArUcoマーカーのセルサイズ（プロジェクターピクセル単位）
CELL_SIZE = 100
# ArUcoマーカーのサイズ（セル内に収まるサイズ）
MARKER_SIZE = 80


class StereoCalibrator:

    SAVE_PATH = "calibration_stereo.json"

    def __init__(self, engine):
        self.engine = engine
        self.proj_w = engine.proj_w
        self.proj_h = engine.proj_h

        # キャリブ結果
        self.H_a = None   # カメラA → プロジェクター
        self.H_b = None   # カメラB → プロジェクター
        self.R = None     # AからBへの回転
        self.T = None     # AからBへの並進
        self.Q = None     # 視差→3D変換行列
        self.K_a = None   # カメラA内部パラメータ
        self.K_b = None   # カメラB内部パラメータ
        self.dist_a = None
        self.dist_b = None
        self._stereo = None  # StereoSGBM

        self._grid_cols = self.proj_w // CELL_SIZE
        self._grid_rows = self.proj_h // CELL_SIZE
        self._aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
        self._aruco_detector = cv2.aruco.ArucoDetector(
            self._aruco_dict, cv2.aruco.DetectorParameters()
        )
        self._marker_map = {}   # marker_id (int) -> (proj_x, proj_y)

    # ------------------------------------------------------------------
    # Public: メインキャリブレーション
    # ------------------------------------------------------------------

    def run(self, cap_a, cap_b) -> bool:
        """
        床・壁・天井の3面でQRグリッドを投影・撮影してキャリブを実行。
        保存済みキャリブがあれば読み込んでスキップ可能。
        """
        print("\n=== STEREO CALIBRATION ===")

        # 保存済みキャリブの確認
        if os.path.exists(self.SAVE_PATH):
            ans = input("保存済みキャリブが見つかりました。読み込みますか？ [y/n]: ").strip()
            if ans.lower() == "y":
                self._load()
                self._init_stereo_matcher()
                return True

        # ArUcoグリッドパターン生成
        print("[Stereo] ArUcoグリッドパターンを生成中…")
        grid_img, self._marker_map = self._make_aruco_grid()

        # 3面分の対応点を収集
        surfaces = ["床", "壁", "天井（or 別の壁）"]
        all_pts_a = []   # [(proj_pts, cam_pts), ...]
        all_pts_b = []

        for i, surface in enumerate(surfaces):
            print(f"\n--- 面 {i+1}/3: {surface} ---")
            print("プロジェクターをこの面に向けて投影してください。")
            print("準備ができたらスペースキーを押してください。ESC=スキップ")

            # 投影
            cv2.imshow("PROJECTOR", grid_img)

            # 待機
            skipped = False
            while True:
                ret_a, frame_a = cap_a.read()
                ret_b, frame_b = cap_b.read()
                if ret_a:
                    cv2.imshow("CAMERA A", frame_a)
                if ret_b:
                    cv2.imshow("CAMERA B", frame_b)
                key = cv2.waitKey(30) & 0xFF
                if key == ord(' '):
                    break
                elif key == 27:
                    skipped = True
                    break

            if skipped:
                print(f"  {surface} スキップ")
                continue

            # 撮影・ArUco検出
            pts_a = self._detect_aruco_correspondence(frame_a, "A")
            pts_b = self._detect_aruco_correspondence(frame_b, "B")

            print(f"  カメラA: {len(pts_a[0])}点検出")
            print(f"  カメラB: {len(pts_b[0])}点検出")

            if len(pts_a[0]) >= 6:
                all_pts_a.append(pts_a)
            if len(pts_b[0]) >= 6:
                all_pts_b.append(pts_b)

        if not all_pts_a or not all_pts_b:
            print("[Stereo] 十分な対応点が取れませんでした。")
            return False

        # ホモグラフィ計算
        print("\n[Stereo] ホモグラフィ計算中…")
        self.H_a = self._compute_homography(all_pts_a)
        self.H_b = self._compute_homography(all_pts_b)

        # ステレオキャリブレーション
        print("[Stereo] ステレオキャリブレーション中…")
        ok = self._stereo_calibrate(all_pts_a, all_pts_b, frame_a.shape[:2])

        if ok:
            self._save()
            self._init_stereo_matcher()
            print("[Stereo] キャリブレーション完了 ✓")
            return True
        else:
            print("[Stereo] キャリブレーション失敗。")
            return False

    # ------------------------------------------------------------------
    # ArUcoグリッド生成
    # ------------------------------------------------------------------

    def _make_aruco_grid(self):
        """
        各cellにArUcoマーカーを埋め込んだグリッド画像を生成。
        マーカーID = row * cols + col (0-indexed)
        """
        grid = np.zeros((self.proj_h, self.proj_w, 3), dtype=np.uint8)
        marker_map = {}

        cols = self.proj_w // CELL_SIZE
        rows = self.proj_h // CELL_SIZE

        marker_id = 0
        for row in range(rows):
            for col in range(cols):
                cx = col * CELL_SIZE + CELL_SIZE // 2
                cy = row * CELL_SIZE + CELL_SIZE // 2

                marker_map[marker_id] = (cx, cy)

                marker_img = cv2.aruco.generateImageMarker(
                    self._aruco_dict, marker_id, MARKER_SIZE
                )
                marker_bgr = cv2.cvtColor(marker_img, cv2.COLOR_GRAY2BGR)

                x0 = col * CELL_SIZE + (CELL_SIZE - MARKER_SIZE) // 2
                y0 = row * CELL_SIZE + (CELL_SIZE - MARKER_SIZE) // 2
                grid[y0:y0+MARKER_SIZE, x0:x0+MARKER_SIZE] = marker_bgr

                marker_id += 1
                if marker_id >= 250:  # DICT_6X6_250 の上限
                    break
            if marker_id >= 250:
                break

        # グリッド線
        for col in range(cols+1):
            cv2.line(grid, (col*CELL_SIZE, 0), (col*CELL_SIZE, self.proj_h), (40,40,40), 1)
        for row in range(rows+1):
            cv2.line(grid, (0, row*CELL_SIZE), (self.proj_w, row*CELL_SIZE), (40,40,40), 1)

        return grid, marker_map

    # ------------------------------------------------------------------
    # ArUco検出 → 対応点取得
    # ------------------------------------------------------------------

    def _detect_aruco_correspondence(self, frame, cam_label):
        """
        カメラ画像からArUcoマーカーを検出し、
        プロジェクター座標との対応点リストを返す。
        Returns: (proj_pts, cam_pts) どちらも np.float32 (N,2)
        """
        corners, ids, _ = self._aruco_detector.detectMarkers(frame)

        proj_pts = []
        cam_pts = []

        if ids is not None:
            for i, mid in enumerate(ids.flatten()):
                if mid in self._marker_map:
                    center = corners[i][0].mean(axis=0)
                    proj_pts.append(self._marker_map[mid])
                    cam_pts.append(center)

        if len(proj_pts) == 0:
            return (np.zeros((0,2), np.float32), np.zeros((0,2), np.float32))

        return (
            np.array(proj_pts, dtype=np.float32),
            np.array(cam_pts,  dtype=np.float32)
        )

    # ------------------------------------------------------------------
    # ホモグラフィ計算（複数面の対応点をまとめて使う）
    # ------------------------------------------------------------------

    def _compute_homography(self, all_pts):
        """
        複数面分の対応点をまとめてホモグラフィを計算。
        RANSACで外れ値を除去。
        """
        proj_all = np.vstack([p[0] for p in all_pts])
        cam_all  = np.vstack([p[1] for p in all_pts])
        H, mask = cv2.findHomography(cam_all, proj_all, cv2.RANSAC, 5.0)
        inliers = mask.sum() if mask is not None else 0
        print(f"  ホモグラフィ: {inliers}/{len(proj_all)}点使用")
        return H

    # ------------------------------------------------------------------
    # ステレオキャリブレーション
    # ------------------------------------------------------------------

    def _stereo_calibrate(self, all_pts_a, all_pts_b, frame_shape):
        """
        共通して見えているQRコードを使ってステレオキャリブ。
        カメラA・Bの内部パラメータと相対位置(R,T)を求める。
        """
        h, w = frame_shape

        # 各面で共通して検出できたQRの3D点（Z=0の平面上）を作成
        obj_points = []  # 3D点（プロジェクター平面上、Z=0）
        img_points_a = []
        img_points_b = []

        for pts_a, pts_b in zip(all_pts_a, all_pts_b):
            proj_a, cam_a = pts_a
            proj_b, cam_b = pts_b

            if len(proj_a) < 6 or len(proj_b) < 6:
                continue

            # 共通のプロジェクター座標を探す
            # 両カメラで同じQRが見えているもの
            # 簡易版: プロジェクター座標が近い点をマッチング
            matched_obj = []
            matched_a = []
            matched_b = []

            for i, pa in enumerate(proj_a):
                dists = np.linalg.norm(proj_b - pa, axis=1)
                j = np.argmin(dists)
                if dists[j] < 5.0:  # 5px以内を同一点とみなす
                    matched_obj.append([pa[0], pa[1], 0.0])  # Z=0
                    matched_a.append(cam_a[i])
                    matched_b.append(cam_b[j])

            if len(matched_obj) >= 6:
                obj_points.append(np.array(matched_obj, dtype=np.float32))
                img_points_a.append(np.array(matched_a, dtype=np.float32))
                img_points_b.append(np.array(matched_b, dtype=np.float32))

        if len(obj_points) < 1:
            print("[Stereo] 共通点が不足しています。")
            return False

        # 初期内部パラメータの推定
        f = max(w, h)
        K_init = np.array([[f, 0, w/2],
                           [0, f, h/2],
                           [0, 0, 1  ]], dtype=np.float64)
        dist_init = np.zeros(5)

        # 各カメラ単体でキャリブ
        try:
            ret_a, self.K_a, self.dist_a, _, _ = cv2.calibrateCamera(
                obj_points, img_points_a, (w, h), K_init.copy(), dist_init.copy(),
                flags=cv2.CALIB_USE_INTRINSIC_GUESS
            )
            ret_b, self.K_b, self.dist_b, _, _ = cv2.calibrateCamera(
                obj_points, img_points_b, (w, h), K_init.copy(), dist_init.copy(),
                flags=cv2.CALIB_USE_INTRINSIC_GUESS
            )
        except Exception as e:
            print(f"[Stereo] 単体キャリブ失敗: {e}")
            return False

        # ステレオキャリブ
        try:
            ret, self.K_a, self.dist_a, self.K_b, self.dist_b, \
            self.R, self.T, E, F = cv2.stereoCalibrate(
                obj_points, img_points_a, img_points_b,
                self.K_a, self.dist_a,
                self.K_b, self.dist_b,
                (w, h),
                flags=cv2.CALIB_FIX_INTRINSIC
            )
            print(f"  ステレオ誤差(RMS): {ret:.3f}px")
        except Exception as e:
            print(f"[Stereo] ステレオキャリブ失敗: {e}")
            return False

        # 整流化行列とQ行列の計算
        R1, R2, P1, P2, self.Q, _, _ = cv2.stereoRectify(
            self.K_a, self.dist_a,
            self.K_b, self.dist_b,
            (w, h), self.R, self.T,
            alpha=0
        )
        self._R1, self._R2 = R1, R2
        self._P1, self._P2 = P1, P2

        # 整流マップを事前計算
        self._map_a1, self._map_a2 = cv2.initUndistortRectifyMap(
            self.K_a, self.dist_a, R1, P1, (w, h), cv2.CV_16SC2)
        self._map_b1, self._map_b2 = cv2.initUndistortRectifyMap(
            self.K_b, self.dist_b, R2, P2, (w, h), cv2.CV_16SC2)

        return True

    # ------------------------------------------------------------------
    # ステレオマッチャー初期化
    # ------------------------------------------------------------------

    def _init_stereo_matcher(self):
        self._stereo = cv2.StereoSGBM_create(
            minDisparity=0,
            numDisparities=64,
            blockSize=5,
            P1=8 * 3 * 5**2,
            P2=32 * 3 * 5**2,
            disp12MaxDiff=1,
            uniquenessRatio=10,
            speckleWindowSize=100,
            speckleRange=32,
            mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY
        )

    # ------------------------------------------------------------------
    # 深度マップ取得（ゲーム中に呼ぶ）
    # ------------------------------------------------------------------

    def get_depth(self, frame_a: np.ndarray, frame_b: np.ndarray) -> np.ndarray:
        """
        2枚のカメラ画像から深度マップを生成。
        Returns: (h, w) float32  値は相対深度（大=遠い）
        """
        if self._stereo is None or self.Q is None:
            return None

        # 整流化
        rect_a = cv2.remap(frame_a, self._map_a1, self._map_a2, cv2.INTER_LINEAR)
        rect_b = cv2.remap(frame_b, self._map_b1, self._map_b2, cv2.INTER_LINEAR)

        # グレースケール変換
        gray_a = cv2.cvtColor(rect_a, cv2.COLOR_BGR2GRAY)
        gray_b = cv2.cvtColor(rect_b, cv2.COLOR_BGR2GRAY)

        # 視差マップ
        disparity = self._stereo.compute(gray_a, gray_b).astype(np.float32) / 16.0

        # 3D点群に変換
        points_3d = cv2.reprojectImageTo3D(disparity, self.Q)
        depth = points_3d[:, :, 2]  # Z成分

        # 正規化（0〜1）
        valid = (disparity > 0) & np.isfinite(depth)
        depth_norm = np.zeros_like(depth)
        if valid.any():
            d_min, d_max = depth[valid].min(), depth[valid].max()
            depth_norm[valid] = (depth[valid] - d_min) / (d_max - d_min + 1e-6)

        return depth_norm

    def get_depth_at_landmark(self, landmark, frame_a, frame_b) -> float:
        """
        MediaPipeのランドマーク位置の深度を返す。
        landmark: MediaPipe landmark object (x, y は正規化済み)
        """
        depth_map = self.get_depth(frame_a, frame_b)
        if depth_map is None:
            return 0.0
        h, w = depth_map.shape
        px = int(landmark.x * w)
        py = int(landmark.y * h)
        px = max(0, min(w-1, px))
        py = max(0, min(h-1, py))
        return float(depth_map[py, px])

    def is_touching_surface(self, landmark, frame_a, frame_b,
                             surface_depth: float, threshold: float = 0.05) -> bool:
        """
        ランドマークが特定の面（床・壁）に触れているか判定。
        surface_depth: その面の深度値（キャリブ時に計測）
        threshold: 許容誤差
        """
        d = self.get_depth_at_landmark(landmark, frame_a, frame_b)
        return abs(d - surface_depth) < threshold

    # ------------------------------------------------------------------
    # 保存・読み込み
    # ------------------------------------------------------------------

    def _save(self):
        def mat(m):
            return m.tolist() if m is not None else None

        data = {
            "H_a":    mat(self.H_a),
            "H_b":    mat(self.H_b),
            "R":      mat(self.R),
            "T":      mat(self.T),
            "Q":      mat(self.Q),
            "K_a":    mat(self.K_a),
            "K_b":    mat(self.K_b),
            "dist_a": mat(self.dist_a),
            "dist_b": mat(self.dist_b),
            "R1":     mat(self._R1) if hasattr(self, "_R1") else None,
            "R2":     mat(self._R2) if hasattr(self, "_R2") else None,
            "P1":     mat(self._P1) if hasattr(self, "_P1") else None,
            "P2":     mat(self._P2) if hasattr(self, "_P2") else None,
        }
        with open(self.SAVE_PATH, "w") as f:
            json.dump(data, f)
        print(f"[Stereo] キャリブ結果を保存: {self.SAVE_PATH}")

    def _load(self):
        with open(self.SAVE_PATH) as f:
            data = json.load(f)

        def arr(k):
            return np.array(data[k]) if data.get(k) else None

        self.H_a    = arr("H_a")
        self.H_b    = arr("H_b")
        self.R      = arr("R")
        self.T      = arr("T")
        self.Q      = arr("Q")
        self.K_a    = arr("K_a")
        self.K_b    = arr("K_b")
        self.dist_a = arr("dist_a")
        self.dist_b = arr("dist_b")
        self._R1    = arr("R1")
        self._R2    = arr("R2")
        self._P1    = arr("P1")
        self._P2    = arr("P2")

        # 整流マップを再構築（解像度が必要なのでダミーサイズで初期化）
        if self.K_a is not None and self._R1 is not None:
            w = int(self.K_a[0, 2] * 2)
            h = int(self.K_a[1, 2] * 2)
            self._map_a1, self._map_a2 = cv2.initUndistortRectifyMap(
                self.K_a, self.dist_a, self._R1, self._P1, (w, h), cv2.CV_16SC2)
            self._map_b1, self._map_b2 = cv2.initUndistortRectifyMap(
                self.K_b, self.dist_b, self._R2, self._P2, (w, h), cv2.CV_16SC2)

        print(f"[Stereo] キャリブ読み込み完了: {self.SAVE_PATH}")
