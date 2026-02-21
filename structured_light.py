"""
StructuredLightScanner
======================
グレイコード法による構造化光スキャン。
プロジェクター + カメラだけで部屋の3D形状（深度マップ）を取得する。

流れ:
  1. 全白/全黒を投影して露出基準を取得
  2. 縦・横それぞれN段階のグレイコード縞を投影して撮影
  3. 各カメラピクセルが「プロジェクターのどのピクセル」に対応するか解析
  4. 三角測量で深度マップを生成

出力:
  depth_map    : (cam_h, cam_w) float32  相対奥行き（大=遠い）
  correspondence: (cam_h, cam_w, 2) int  各カメラpxに対応するプロジェクターpx(x,y)
"""

import time
import numpy as np
import cv2


class StructuredLightScanner:

    def __init__(self, proj_w: int, proj_h: int, n_bits: int = 8):
        """
        proj_w, proj_h : プロジェクター解像度
        n_bits         : グレイコードのビット数（縦横それぞれ）
                         8bit → 256段階の分解能
        """
        self.proj_w = proj_w
        self.proj_h = proj_h
        self.n_bits = n_bits

        # 結果
        self.depth_map: np.ndarray = None          # (h, w) float32
        self.correspondence: np.ndarray = None     # (h, w, 2) int32
        self.mask_reliable: np.ndarray = None      # (h, w) bool 信頼できる領域

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def scan(self, cap, proj_window: str = "PROJECTOR") -> bool:
        """
        cap         : cv2.VideoCapture
        proj_window : cv2.imshow のウィンドウ名（エンジンと共有）

        Returns True on success.
        """
        print("\n=== STRUCTURED LIGHT SCAN ===")
        print("部屋を暗くしてください。スキャン中は動かないでください。")
        print("スペースキーで開始 / ESCでスキップ\n")

        # 待機
        while True:
            ret, frame = cap.read()
            if not ret:
                return False
            cv2.imshow("CAMERA (debug)", frame)
            info = np.zeros((self.proj_h, self.proj_w, 3), dtype=np.uint8)
            cv2.putText(info, "STRUCTURED LIGHT SCAN", (40, self.proj_h//2 - 30),
                        cv2.FONT_HERSHEY_DUPLEX, 1.2, (0, 255, 200), 2)
            cv2.putText(info, "Space=Start  ESC=Skip", (40, self.proj_h//2 + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (180, 180, 180), 1)
            cv2.imshow(proj_window, info)
            key = cv2.waitKey(30) & 0xFF
            if key == ord(' '):
                break
            elif key == 27:
                print("[SL] Skipped.")
                return False

        cam_h, cam_w = frame.shape[:2]
        total_patterns = 2 + self.n_bits * 2  # white/black + H×n + V×n
        step = 0

        def show_progress(label):
            nonlocal step
            step += 1
            pct = int(step / total_patterns * 100)
            bar = "█" * (pct // 5) + "░" * (20 - pct // 5)
            print(f"  [{bar}] {pct:3d}%  {label}")

        # --- Step 1: 白・黒の基準撮影 ---
        white_img, black_img = self._capture_reference(cap, proj_window, show_progress)
        if white_img is None:
            return False

        # 有効領域マスク（白と黒の差が十分ある = プロジェクターが当たっている）
        diff = white_img.astype(np.float32) - black_img.astype(np.float32)
        self.mask_reliable = diff > 20  # 輝度差20以上を信頼領域

        # --- Step 2: 横縞（水平方向 → X座標復元） ---
        print("  水平パターン投影中…")
        h_codes = self._capture_graycode_axis(
            cap, proj_window, axis="horizontal",
            show_progress=show_progress,
            white_img=white_img, black_img=black_img
        )

        # --- Step 3: 縦縞（垂直方向 → Y座標復元） ---
        print("  垂直パターン投影中…")
        v_codes = self._capture_graycode_axis(
            cap, proj_window, axis="vertical",
            show_progress=show_progress,
            white_img=white_img, black_img=black_img
        )

        # --- Step 4: グレイコード → 二進数変換 ---
        proj_x = self._gray_to_binary(h_codes)  # カメラpxごとの対応プロジェクターX
        proj_y = self._gray_to_binary(v_codes)  # カメラpxごとの対応プロジェクターY

        # 正規化（0〜proj_w/h の範囲に）
        proj_x = (proj_x / (2**self.n_bits - 1) * (self.proj_w - 1)).astype(np.int32)
        proj_y = (proj_y / (2**self.n_bits - 1) * (self.proj_h - 1)).astype(np.int32)

        self.correspondence = np.stack([proj_x, proj_y], axis=-1)  # (h, w, 2)

        # --- Step 5: 深度マップ生成（三角測量の簡易版） ---
        self.depth_map = self._estimate_depth(proj_x, cam_w)

        # マスク適用
        self.depth_map[~self.mask_reliable] = 0

        # プレビュー
        self._show_result(proj_window)

        print("[SL] スキャン完了 ✓\n")
        return True

    # ------------------------------------------------------------------
    # 基準撮影（白・黒）
    # ------------------------------------------------------------------

    def _capture_reference(self, cap, proj_window, show_progress):
        # 白
        pattern = np.ones((self.proj_h, self.proj_w, 3), dtype=np.uint8) * 255
        cv2.imshow(proj_window, pattern)
        cv2.waitKey(200)  # プロジェクター反映待ち
        white = self._capture_gray(cap)
        show_progress("白基準")

        # 黒
        pattern[:] = 0
        cv2.imshow(proj_window, pattern)
        cv2.waitKey(200)
        black = self._capture_gray(cap)
        show_progress("黒基準")

        return white, black

    # ------------------------------------------------------------------
    # グレイコード撮影
    # ------------------------------------------------------------------

    def _capture_graycode_axis(self, cap, proj_window, axis, show_progress,
                                white_img, black_img):
        """
        axis: "horizontal" → X方向の縞（縦縞）
              "vertical"   → Y方向の縞（横縞）
        Returns: (cam_h, cam_w) int32 グレイコード値
        """
        cam_h, cam_w = white_img.shape[:2]
        codes = np.zeros((cam_h, cam_w), dtype=np.int32)
        diff_base = white_img.astype(np.float32) - black_img.astype(np.float32)

        for bit in range(self.n_bits):
            # グレイコードパターン生成
            pattern = self._make_graycode_pattern(bit, axis)
            cv2.imshow(proj_window, pattern)
            cv2.waitKey(150)  # プロジェクター安定待ち

            img = self._capture_gray(cap)
            show_progress(f"{axis} bit{bit}")

            # 白基準で正規化 → 明暗判定
            img_f = img.astype(np.float32)
            normalized = (img_f - black_img.astype(np.float32)) / (diff_base + 1e-6)
            bit_val = (normalized > 0.5).astype(np.int32)

            codes |= (bit_val << (self.n_bits - 1 - bit))

        return codes

    def _make_graycode_pattern(self, bit: int, axis: str) -> np.ndarray:
        """指定ビットのグレイコード縞パターンを生成"""
        if axis == "horizontal":
            size = self.proj_w
        else:
            size = self.proj_h

        # ピクセルインデックス → グレイコードのbit番目を取得
        indices = np.arange(size, dtype=np.int32)
        gray = indices ^ (indices >> 1)  # binary → gray code
        bit_vals = ((gray >> (self.n_bits - 1 - bit)) & 1) * 255

        pattern = np.zeros((self.proj_h, self.proj_w), dtype=np.uint8)
        if axis == "horizontal":
            pattern[:, :] = bit_vals[np.newaxis, :]
        else:
            pattern[:, :] = bit_vals[:, np.newaxis]

        return cv2.cvtColor(pattern, cv2.COLOR_GRAY2BGR)

    # ------------------------------------------------------------------
    # グレイコード → 二進数
    # ------------------------------------------------------------------

    @staticmethod
    def _gray_to_binary(gray: np.ndarray) -> np.ndarray:
        """グレイコード値を通常の二進数（インデックス）に変換"""
        mask = gray >> 1
        result = gray.copy()
        while mask.any():
            result ^= mask
            mask >>= 1
        return result

    # ------------------------------------------------------------------
    # 深度推定（簡易三角測量）
    # ------------------------------------------------------------------

    def _estimate_depth(self, proj_x: np.ndarray, cam_w: int) -> np.ndarray:
        """
        カメラX座標とプロジェクターX座標の差（視差）から相対深度を推定。
        実際の物理距離ではなく相対値（大=遠い）。
        正確な深度にはカメラ・プロジェクターの物理距離とfocal lengthが必要。
        """
        cam_x = np.tile(np.arange(cam_w, dtype=np.float32), (proj_x.shape[0], 1))
        proj_x_f = proj_x.astype(np.float32) / (self.proj_w - 1) * (cam_w - 1)

        disparity = cam_x - proj_x_f
        # 視差0除算を避ける
        depth = np.where(np.abs(disparity) > 1, 1.0 / (np.abs(disparity) + 1e-6), 0)
        # 正規化
        valid = depth > 0
        if valid.any():
            depth[valid] = (depth[valid] - depth[valid].min()) / (depth[valid].max() - depth[valid].min() + 1e-6)
        return depth.astype(np.float32)

    # ------------------------------------------------------------------
    # キャプチャユーティリティ
    # ------------------------------------------------------------------

    def _capture_gray(self, cap, n_frames: int = 3) -> np.ndarray:
        """複数フレーム平均でノイズ低減"""
        frames = []
        for _ in range(n_frames):
            ret, frame = cap.read()
            if ret:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
                frames.append(gray)
        if not frames:
            return np.zeros((480, 640), dtype=np.float32)
        return np.mean(frames, axis=0).astype(np.float32)

    # ------------------------------------------------------------------
    # 結果プレビュー
    # ------------------------------------------------------------------

    def _show_result(self, proj_window: str):
        if self.depth_map is None:
            return

        # 深度マップをカラーマップで可視化
        depth_vis = (self.depth_map * 255).astype(np.uint8)
        colored = cv2.applyColorMap(depth_vis, cv2.COLORMAP_JET)
        # プロジェクター解像度にリサイズ
        colored_proj = cv2.resize(colored, (self.proj_w, self.proj_h))
        cv2.putText(colored_proj, "3D DEPTH MAP (5s preview)",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255,255,255), 2)
        cv2.putText(colored_proj, "Blue=Near  Red=Far",
                    (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200,200,200), 1)
        cv2.imshow(proj_window, colored_proj)
        cv2.waitKey(5000)

    # ------------------------------------------------------------------
    # ヘルパー（プラグインから使う）
    # ------------------------------------------------------------------

    def get_depth_at(self, cam_x: int, cam_y: int) -> float:
        """カメラ座標の深度を返す（0〜1、大=遠い）"""
        if self.depth_map is None:
            return 0.0
        h, w = self.depth_map.shape
        if 0 <= cam_y < h and 0 <= cam_x < w:
            return float(self.depth_map[cam_y, cam_x])
        return 0.0

    def cam_to_proj_3d(self, cam_x: int, cam_y: int):
        """
        構造化光の対応関係を使ってカメラ座標→プロジェクター座標に変換。
        ホモグラフィより正確（平面前提なし）。
        """
        if self.correspondence is None:
            return None
        h, w = self.correspondence.shape[:2]
        if 0 <= cam_y < h and 0 <= cam_x < w:
            px, py = self.correspondence[cam_y, cam_x]
            return int(px), int(py)
        return None

    def get_surface_normal_map(self) -> np.ndarray:
        """
        深度マップから法線マップを生成。
        床（水平面）と壁（垂直面）の区別に使える。
        Returns: (h, w, 3) float32 法線ベクトル
        """
        if self.depth_map is None:
            return None
        depth = self.depth_map.copy()
        dzdx = cv2.Sobel(depth, cv2.CV_32F, 1, 0, ksize=5)
        dzdy = cv2.Sobel(depth, cv2.CV_32F, 0, 1, ksize=5)
        normal = np.dstack([-dzdx, -dzdy, np.ones_like(depth)])
        norm = np.linalg.norm(normal, axis=2, keepdims=True)
        normal /= (norm + 1e-6)
        return normal

    def classify_surfaces(self, normal_threshold: float = 0.7) -> dict:
        """
        法線マップから床・壁を自動分類。
        Returns: {"floor": mask, "wall": mask} (各々 bool array)
        """
        normals = self.get_surface_normal_map()
        if normals is None:
            return {}
        # 法線のZ成分が大きい = 水平面 = 床/天井
        # 法線のX/Y成分が大きい = 垂直面 = 壁
        nz = np.abs(normals[:, :, 2])
        floor_mask = (nz > normal_threshold) & self.mask_reliable
        wall_mask  = (nz < (1 - normal_threshold)) & self.mask_reliable
        return {
            "floor": floor_mask,
            "wall":  wall_mask,
        }
