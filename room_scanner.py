"""
RoomScanner: 起動時1回だけ部屋をスキャンして床・壁・障害物を認識。

スキャン順序:
  1. カメラで部屋を1枚撮影
  2. Gemini Vision に1回だけ送り、ゾーン分類（JSON）を取得
  3. JSONからマスクを生成
  4. Gemini Image Generation でジャングル背景を1枚生成
  5. マスクをプロジェクター座標系に変換
"""
import os
import json
import re
import base64
import numpy as np
import cv2
from dotenv import load_dotenv

load_dotenv()

try:
    from google import genai
    from google.genai import types as genai_types
    from PIL import Image
    import io
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False
    print("[RoomScanner] google-genai not installed.")


ZONE_COLORS = {
    "floor":          (0,   200, 80),
    "floor_weighted": (0,   180, 180),
    "wall":           (200, 100, 0),
    "wall_danger":    (0,   50,  220),
    "platform":       (200, 200, 0),
}

ZONE_LABELS_JP = {
    "floor":          "床",
    "floor_weighted": "床(錘付き)",
    "wall":           "壁",
    "wall_danger":    "壁(危険物)",
    "platform":       "台",
}

ZONE_LABELS = list(ZONE_COLORS.keys())


class RoomScanner:
    def __init__(self, engine):
        self.engine = engine
        self.masks_proj = {}
        self.masks_cam  = {}
        self._gemini_model = None
        self._gemini_ok = False
        self.cell_grid = {}
        self.background_image = None

        if GEMINI_AVAILABLE:
            self._init_gemini()
        else:
            print("[RoomScanner] Gemini not available — falling back to manual polygon mode.")

    # ------------------------------------------------------------------
    # Gemini init
    # ------------------------------------------------------------------

    def _init_gemini(self):
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            print("[RoomScanner] GOOGLE_API_KEY not set. Falling back to manual mode.")
            return
        try:
            self._gemini_client = genai.Client(api_key=api_key)
            self._gemini_ok = True
            print("[RoomScanner] Gemini Vision & Image Generation ready ✓")
        except Exception as e:
            print(f"[RoomScanner] Gemini init failed: {e}")

    # ------------------------------------------------------------------
    # Public: scan once
    # ------------------------------------------------------------------

    def scan(self, cap, frame: np.ndarray):
        print("\n=== ROOM SCAN ===")

        if self._gemini_ok:
            self._scan_once(cap, frame)
            # Geminiモードはproj_frameで直接masks_projを生成済み → 変換不要
        else:
            self._scan_polygon(frame)
            self._build_proj_masks(frame.shape[:2])  # 手動モードのみカメラ→プロジェクター変換

        self._show_result()
        print("[RoomScanner] Scan complete ✓\n")

    # ------------------------------------------------------------------
    # One-shot: 分類 + 背景生成
    # ------------------------------------------------------------------

    def _show_status(self, line1: str, line2: str = "", line3: str = ""):
        """プロジェクターにステータスメッセージを表示"""
        proj_h = self.engine.proj_h
        proj_w = self.engine.proj_w
        canvas = np.zeros((proj_h, proj_w, 3), dtype=np.uint8)
        # 薄いグリッドで雰囲気を出す
        for x in range(0, proj_w, 80):
            cv2.line(canvas, (x, 0), (x, proj_h), (20, 20, 20), 1)
        for y in range(0, proj_h, 80):
            cv2.line(canvas, (0, y), (proj_w, y), (20, 20, 20), 1)
        # テキスト
        y_base = proj_h // 2 - 60
        for i, text in enumerate([line1, line2, line3]):
            if not text:
                continue
            scale = 1.4 if i == 0 else 0.9
            color = (0, 220, 120) if i == 0 else (160, 160, 160)
            thickness = 3 if i == 0 else 1
            tw = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0][0]
            cv2.putText(canvas, text, ((proj_w - tw) // 2, y_base + i * 60),
                        cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness)
        cv2.imshow(self.engine.window_name, canvas)
        cv2.waitKey(1)

    def _scan_once(self, cap, frame: np.ndarray):
        """
        1. カメラ画像をプロジェクター座標系に変換（投影エリアのみ）
        2. その画像をGeminiに1回送ってゾーン分類JSON取得
        3. JSONのpolygon座標 = そのままプロジェクター座標
        4. Gemini Image Generationで背景画像を1枚生成
        """
        proj_h = self.engine.proj_h
        proj_w = self.engine.proj_w
        H = self.engine.homography

        print("[RoomScanner] 部屋をスキャン中...")

        # カメラ画像をプロジェクター座標系にワープ
        if H is not None:
            proj_frame = cv2.warpPerspective(frame, H, (proj_w, proj_h))
            print("[RoomScanner] カメラ画像 → プロジェクター座標系に変換済み")
        else:
            proj_frame = cv2.resize(frame, (proj_w, proj_h))
            print("[RoomScanner] ホモグラフィーなし、リサイズのみ")

        # プレビューを1秒表示
        cv2.imshow(self.engine.window_name, proj_frame)
        cv2.waitKey(1000)

        # Step 1: 分類中ステータス表示
        self._show_status("Analyzing room...", "Detecting floor, walls and zones", "Please wait")
        print("[RoomScanner] Classifying room with Gemini (1 API call)...", flush=True)
        zones_data = self._classify_room_once(proj_frame)

        if zones_data:
            self._build_masks_from_zones_proj(zones_data, proj_h, proj_w)
            print(f"[RoomScanner] {len(zones_data)} zones detected")
            self._show_classification_result(zones_data, proj_frame)
        else:
            print("[RoomScanner] Classification failed. Treating all as floor.")
            self.masks_proj["floor"] = np.ones((proj_h, proj_w), dtype=np.uint8) * 255

        # Step 2: 背景生成中ステータス表示
        self._show_status("Generating jungle background...", "AI is painting your room", "Almost there!")
        print("[RoomScanner] Generating background image...", flush=True)
        self._generate_background_once(proj_frame, zones_data)

    def _show_classification_result(self, zones_data: list, proj_frame: np.ndarray):
        """分類結果をカラーオーバーレイ + ゾーン名テキストで3秒表示"""
        proj_h = self.engine.proj_h
        proj_w = self.engine.proj_w

        # 部屋画像を暗くしてベースに
        vis = cv2.addWeighted(proj_frame, 0.4, np.zeros_like(proj_frame), 0.6, 0)

        # 各ゾーンのマスクを色付きで重ねる
        for zone, mask in self.masks_proj.items():
            if mask.sum() == 0:
                continue
            color = ZONE_COLORS[zone]
            overlay = np.zeros_like(vis)
            overlay[mask > 0] = color
            vis = cv2.addWeighted(vis, 1.0, overlay, 0.5, 0)

            # ゾーン名をマスクの重心に表示
            pts = np.argwhere(mask > 0)
            if len(pts):
                cy, cx = pts.mean(axis=0).astype(int)
                label = zone.upper()
                tw = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)[0][0]
                cv2.putText(vis, label, (cx - tw // 2, cy + 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 4)
                cv2.putText(vis, label, (cx - tw // 2, cy + 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)

        # ヘッダー
        cv2.putText(vis, "Classification Result", (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 4)
        cv2.putText(vis, "Classification Result", (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 220, 120), 2)

        cv2.imshow(self.engine.window_name, vis)
        cv2.waitKey(3000)

    def _classify_room_once(self, frame: np.ndarray) -> list:
        """
        ArUcoキャリブレーションと同じ6x4グリッドで各セルを分類。
        グリッド線を描画した画像をGeminiに1回送り、全セルの分類をJSONで返させる。
        返り値: [{"row": 0, "col": 0, "zone": "wall"}, ...]
        """
        h, w = frame.shape[:2]

        # ArUcoグリッドと同じCOLS/ROWSを取得
        aruco_info = getattr(self.engine, 'aruco_grid_info', {})
        if aruco_info:
            total = len(aruco_info)
            # COLS=6, ROWS=4 のようにCOLSを逆算
            COLS = 6
            ROWS = total // COLS
        else:
            COLS, ROWS = 6, 4

        cell_w = w // COLS
        cell_h = h // ROWS

        # グリッド線を描画してGeminiに見せる
        grid_vis = frame.copy()
        for c in range(COLS + 1):
            cv2.line(grid_vis, (c * cell_w, 0), (c * cell_w, h), (0, 255, 0), 1)
        for r in range(ROWS + 1):
            cv2.line(grid_vis, (0, r * cell_h), (w, r * cell_h), (0, 255, 0), 1)
        for r in range(ROWS):
            for c in range(COLS):
                cv2.putText(grid_vis, f"{c},{r}",
                            (c * cell_w + 4, r * cell_h + 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

        rgb = cv2.cvtColor(grid_vis, cv2.COLOR_BGR2RGB)
        _, buf = cv2.imencode('.jpg', rgb, [cv2.IMWRITE_JPEG_QUALITY, 85])
        img_b64 = base64.b64encode(buf).decode()

        prompt = f"""This room image is divided into a {COLS}x{ROWS} grid (columns 0-{COLS-1}, rows 0-{ROWS-1}).
Classify each cell into one of these zones:
- floor: walkable floor surface
- wall: wall, door, or vertical surface
- floor_weighted: hazardous floor (obstacles, furniture on floor)
- wall_danger: dangerous wall area
- platform: elevated surface you can stand on

Return ONLY a JSON array, no explanation:
[{{"row": 0, "col": 0, "zone": "wall"}}, {{"row": 0, "col": 1, "zone": "wall"}}, ...]

Include all {COLS * ROWS} cells."""

        try:
            response = self._gemini_client.models.generate_content(
                model='gemini-2.5-flash-lite',
                contents=[
                    genai_types.Part.from_bytes(data=base64.b64decode(img_b64), mime_type='image/jpeg'),
                    prompt,
                ],
            )
            text = response.text.strip()
            print(f"[RoomScanner] Gemini response (first 300 chars):\n{text[:300]}")

            json_match = re.search(r'\[.*\]', text, re.DOTALL)
            if json_match:
                cells = json.loads(json_match.group())
                for c in cells:
                    print(f"  ({c['col']},{c['row']}): {c['zone']}")
                return cells
        except Exception as e:
            print(f"[RoomScanner] Classification error: {e}")

        return []

    def _build_masks_from_zones_proj(self, zones_data: list, h: int, w: int):
        """セルごとの分類結果からプロジェクター座標マスクを生成"""
        aruco_info = getattr(self.engine, 'aruco_grid_info', {})
        COLS = 6
        ROWS = len(aruco_info) // COLS if aruco_info else 4
        cell_w = w // COLS
        cell_h = h // ROWS

        for zone in ZONE_LABELS:
            self.masks_proj[zone] = np.zeros((h, w), dtype=np.uint8)

        for item in zones_data:
            zone = item.get("zone", "floor")
            row = item.get("row", 0)
            col = item.get("col", 0)
            if zone not in self.masks_proj:
                continue
            x0, y0 = col * cell_w, row * cell_h
            x1, y1 = x0 + cell_w, y0 + cell_h
            cv2.rectangle(self.masks_proj[zone], (x0, y0), (x1, y1), 255, -1)

    def _generate_background_once(self, frame: np.ndarray, zones_data: list):
        """
        部屋の写真 + ゾーン情報をもとに、
        Gemini Image Generationでジャングル背景を1枚生成。
        """
        if not self._gemini_ok:
            self.background_image = self._generate_placeholder_background()
            return

        zone_list = list(set(item.get("zone", "") for item in zones_data)) if zones_data else []
        zone_desc = f"Zones detected: {', '.join(zone_list)}." if zone_list else ""

        prompt = f"""Generate a jungle-themed game background image for projection mapping onto this room.
{zone_desc}

Requirements:
- Keep the room structure (floor, walls, doors) in the same positions
- Floor areas -> jungle ground (dirt, grass, fallen leaves)
- Wall areas -> dense jungle (trees, vines, large leaves)
- Match the aspect ratio {self.engine.proj_w}x{self.engine.proj_h}
- Vivid game-like colors, top-down and front-facing mixed perspective
- This will be projected onto a real room wall/floor

Return ONLY the image, no text."""

        try:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            _, buf = cv2.imencode('.jpg', rgb, [cv2.IMWRITE_JPEG_QUALITY, 85])
            img_bytes_raw = buf.tobytes()

            response = self._gemini_client.models.generate_content(
                model='gemini-2.5-flash-image',
                contents=[
                    genai_types.Part.from_bytes(data=img_bytes_raw, mime_type='image/jpeg'),
                    prompt,
                ],
                config=genai_types.GenerateContentConfig(
                    response_modalities=['IMAGE', 'TEXT'],
                ),
            )

            for part in response.candidates[0].content.parts:
                if part.inline_data is not None:
                    img_bytes = part.inline_data.data
                    if isinstance(img_bytes, str):
                        img_bytes = base64.b64decode(img_bytes)
                    pil_img = Image.open(io.BytesIO(img_bytes))
                    rgb_arr = np.array(pil_img)
                    bgr = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR)
                    bgr = cv2.resize(bgr, (self.engine.proj_w, self.engine.proj_h))
                    self.background_image = bgr
                    print(f"[RoomScanner] 背景画像生成完了 ✓ ({pil_img.size[0]}x{pil_img.size[1]})")
                    return

            print("[RoomScanner] 背景画像が返されませんでした。プレースホルダーを使用。")
            self.background_image = self._generate_placeholder_background()

        except Exception as e:
            print(f"[RoomScanner] 背景生成エラー: {e}")
            self.background_image = self._generate_placeholder_background()

    # ------------------------------------------------------------------
    # 結果表示
    # ------------------------------------------------------------------

    def _show_result(self):
        proj_h = self.engine.proj_h
        proj_w = self.engine.proj_w

        # 背景画像があれば使用、なければカラーマスク
        if self.background_image is not None:
            vis = self.background_image.copy()
        else:
            vis = np.zeros((proj_h, proj_w, 3), dtype=np.uint8)
            for zone, mask in self.masks_proj.items():
                color = ZONE_COLORS[zone]
                colored = np.zeros_like(vis)
                colored[mask > 0] = color
                vis = cv2.addWeighted(vis, 1.0, colored, 0.6, 0)

        # Zone labels
        for zone, mask in self.masks_proj.items():
            pts = np.argwhere(mask > 0)
            if len(pts):
                cy, cx = pts.mean(axis=0).astype(int)
                cv2.putText(vis, zone.upper(), (cx - 30, cy),
                            cv2.FONT_HERSHEY_DUPLEX, 1.0, (0, 0, 0), 4)
                cv2.putText(vis, zone.upper(), (cx - 30, cy),
                            cv2.FONT_HERSHEY_DUPLEX, 1.0, (255, 255, 255), 2)

        cv2.imshow(self.engine.window_name, vis)
        cv2.waitKey(3000)

    # ------------------------------------------------------------------
    # Fallback: 手動ポリゴン
    # ------------------------------------------------------------------

    def _scan_polygon(self, frame: np.ndarray):
        h, w = frame.shape[:2]
        print("Manual polygon mode. LClick=add vertex, RClick=close, TAB=next zone, ESC=done")

        zone_polys = {z: [] for z in ZONE_LABELS}
        current_zone_idx = 0
        current_pts = []
        win = "ROOM SCAN"
        cv2.namedWindow(win)
        click_buf = {"event": None, "x": 0, "y": 0}

        def on_mouse(event, x, y, flags, param):
            click_buf["event"] = event
            click_buf["x"] = x
            click_buf["y"] = y

        cv2.setMouseCallback(win, on_mouse)

        while True:
            display = frame.copy()
            zone = ZONE_LABELS[current_zone_idx]
            color = ZONE_COLORS[zone]

            for z, polys in zone_polys.items():
                for poly in polys:
                    if len(poly) >= 3:
                        pts_arr = np.array(poly, np.int32).reshape(-1, 1, 2)
                        cv2.fillPoly(display, [pts_arr], ZONE_COLORS[z])
                        cv2.polylines(display, [pts_arr], True, ZONE_COLORS[z], 2)

            for pt in current_pts:
                cv2.circle(display, pt, 5, color, -1)
            if len(current_pts) >= 2:
                cv2.polylines(display, [np.array(current_pts, np.int32)], False, color, 2)

            cv2.putText(display, f"Zone: {zone}  TAB=next  ESC=done",
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            cv2.imshow(win, display)
            key = cv2.waitKey(20) & 0xFF

            ev = click_buf["event"]
            if ev == cv2.EVENT_LBUTTONDOWN:
                current_pts.append((click_buf["x"], click_buf["y"]))
                click_buf["event"] = None
            elif ev == cv2.EVENT_RBUTTONDOWN:
                if len(current_pts) >= 3:
                    zone_polys[zone].append(list(current_pts))
                current_pts = []
                click_buf["event"] = None

            if key == 9:  # TAB
                if len(current_pts) >= 3:
                    zone_polys[zone].append(list(current_pts))
                    current_pts = []
                current_zone_idx = (current_zone_idx + 1) % len(ZONE_LABELS)
            elif key == 27:
                break

        cv2.destroyWindow(win)

        for zone, polys in zone_polys.items():
            if not polys:
                continue
            mask = np.zeros((h, w), dtype=np.uint8)
            for poly in polys:
                pts_arr = np.array(poly, np.int32).reshape(-1, 1, 2)
                cv2.fillPoly(mask, [pts_arr], 255)
            self.masks_cam[zone] = mask

    # ------------------------------------------------------------------
    # カメラ→プロジェクター座標変換
    # ------------------------------------------------------------------

    def _build_proj_masks(self, cam_shape):
        proj_h = self.engine.proj_h
        proj_w = self.engine.proj_w
        H = self.engine.homography

        if H is None:
            for zone, mask in self.masks_cam.items():
                self.masks_proj[zone] = cv2.resize(mask, (proj_w, proj_h))
            return

        for zone, mask in self.masks_cam.items():
            warped = cv2.warpPerspective(mask, H, (proj_w, proj_h))
            self.masks_proj[zone] = warped
            print(f"  [proj mask] {zone}: {(warped > 0).sum()} px")

    # ------------------------------------------------------------------
    # プレースホルダー背景
    # ------------------------------------------------------------------

    def _generate_placeholder_background(self) -> np.ndarray:
        proj_h = self.engine.proj_h
        proj_w = self.engine.proj_w
        bg = np.zeros((proj_h, proj_w, 3), dtype=np.uint8)
        placeholder_colors = {
            "floor":          (60, 80, 40),
            "floor_weighted": (40, 60, 50),
            "wall":           (40, 100, 40),
            "wall_danger":    (80, 50, 100),
            "platform":       (100, 100, 100),
        }
        for zone, mask in self.masks_proj.items():
            if mask.sum() == 0:
                continue
            color = placeholder_colors.get(zone, (80, 80, 80))
            bg[mask > 0] = color
        return bg

    # ------------------------------------------------------------------
    # Public helpers for plugins
    # ------------------------------------------------------------------

    def get_mask(self, zone: str) -> np.ndarray:
        if zone in self.masks_proj:
            return self.masks_proj[zone]
        return np.ones((self.engine.proj_h, self.engine.proj_w), dtype=np.uint8) * 255

    def sample_point(self, zone: str, margin: int = 30) -> tuple:
        mask = self.get_mask(zone)
        if margin > 0:
            kernel = np.ones((margin * 2, margin * 2), np.uint8)
            mask = cv2.erode(mask, kernel)
        ys, xs = np.where(mask > 0)
        if len(xs) == 0:
            return (self.engine.proj_w // 2, self.engine.proj_h // 2)
        idx = np.random.randint(len(xs))
        return int(xs[idx]), int(ys[idx])

    def in_zone(self, zone: str, proj_x: int, proj_y: int) -> bool:
        mask = self.get_mask(zone)
        h, w = mask.shape
        if 0 <= proj_y < h and 0 <= proj_x < w:
            return mask[proj_y, proj_x] > 0
        return False

    def has_zone(self, zone: str) -> bool:
        return zone in self.masks_proj and self.masks_proj[zone].sum() > 0

    def get_background(self) -> np.ndarray:
        if self.background_image is None:
            return self._generate_placeholder_background()
        return self.background_image
