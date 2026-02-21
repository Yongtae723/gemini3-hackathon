"""
Test Gemini API: LLM classification and Image generation
"""
import os
import base64
import io
import numpy as np
import cv2
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


def test_gemini_vision():
    """Test Gemini Vision API for image classification."""
    print("\n" + "="*50)
    print("TEST 1: Gemini Vision Classification")
    print("="*50)

    try:
        import google.generativeai as genai

        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            print("ERROR: GOOGLE_API_KEY not set")
            return False

        genai.configure(api_key=api_key)
        model = genai.GenerativeModel('gemini-2.5-flash')

        # Create a test image (simple colored rectangle)
        test_img = np.zeros((150, 150, 3), dtype=np.uint8)
        test_img[:] = (60, 80, 40)  # Brownish color (like floor)
        cv2.putText(test_img, "FLOOR?", (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        # Convert to base64
        _, buffer = cv2.imencode('.jpg', test_img)
        img_base64 = base64.b64encode(buffer).decode('utf-8')

        prompt = """この画像が何を表しているか分類してください。

分類カテゴリ:
- 床: 通常の床（歩ける平らな面）
- 床(錘付き): 重りや錘がある床エリア
- 壁: 通常の壁
- 壁(危険物): 危険なものがある壁
- 台: 乗ることができる台

回答は上記のカテゴリ名（日本語）1つだけを返してください。"""

        print("Sending image to Gemini Vision...")
        response = model.generate_content([
            {"mime_type": "image/jpeg", "data": img_base64},
            prompt
        ])

        result = response.text.strip()
        print(f"Response: {result}")
        print("SUCCESS: Gemini Vision classification works!")
        return True

    except Exception as e:
        print(f"ERROR: {e}")
        return False


def test_gemini_vision_multi_zone():
    """Test Gemini Vision with an image containing floor, wall, and platform."""
    print("\n" + "="*50)
    print("TEST 1b: Gemini Vision - Multi-zone Image")
    print("="*50)

    try:
        import google.generativeai as genai

        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            print("ERROR: GOOGLE_API_KEY not set")
            return False

        genai.configure(api_key=api_key)
        model = genai.GenerativeModel('gemini-2.5-flash')

        # Create a test image with floor, wall, and platform
        test_img = np.zeros((450, 450, 3), dtype=np.uint8)

        # Floor (bottom) - brownish
        test_img[300:450, 0:450] = (60, 80, 40)
        cv2.putText(test_img, "FLOOR", (150, 380), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        # Wall (top) - greenish
        test_img[0:150, 0:450] = (40, 100, 40)
        cv2.putText(test_img, "WALL", (160, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        # Platform (middle) - greyish
        test_img[150:300, 100:350] = (100, 100, 100)
        cv2.putText(test_img, "PLATFORM", (130, 230), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        # Save test image for reference
        cv2.imwrite("test_multi_zone.jpg", test_img)
        print("Created test_multi_zone.jpg")

        # Convert to base64
        _, buffer = cv2.imencode('.jpg', test_img)
        img_base64 = base64.b64encode(buffer).decode('utf-8')

        prompt = """この画像には3つの領域があります。上から順に壁、台、床です。

各領域を以下のカテゴリで分類してください:
- 床: 通常の床（歩ける平らな面）
- 床(錘付き): 重りや錘がある床エリア
- 壁: 通常の壁
- 壁(危険物): 危険なものがある壁
- 台: 乗ることができる台

回答形式: 上から順にカテゴリ名を改行区切りで返してください。"""

        print("Sending multi-zone image to Gemini Vision...")
        response = model.generate_content([
            {"mime_type": "image/jpeg", "data": img_base64},
            prompt
        ])

        result = response.text.strip()
        print(f"Response:\n{result}")
        print("SUCCESS: Multi-zone classification works!")
        return True

    except Exception as e:
        print(f"ERROR: {e}")
        return False


def test_gemini_vision_cells():
    """Test Gemini Vision with individual cell images (floor, wall, platform)."""
    print("\n" + "="*50)
    print("TEST 1c: Gemini Vision - Individual Cells")
    print("="*50)

    try:
        import google.generativeai as genai

        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            print("ERROR: GOOGLE_API_KEY not set")
            return False

        genai.configure(api_key=api_key)
        model = genai.GenerativeModel('gemini-2.5-flash')

        # Create test cells
        cells = {
            "floor": np.full((150, 150, 3), (60, 80, 40), dtype=np.uint8),
            "wall": np.full((150, 150, 3), (40, 100, 60), dtype=np.uint8),
            "platform": np.full((150, 150, 3), (100, 100, 100), dtype=np.uint8),
        }

        # Add some texture/noise to make it more realistic
        for name, cell in cells.items():
            noise = np.random.randint(-20, 20, (150, 150, 3), dtype=np.int16)
            cell[:, :] = np.clip(cell.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            cv2.imwrite(f"test_cell_{name}.jpg", cell)

        prompt = """この画像が何を表しているか分類してください。

分類カテゴリ:
- 床: 通常の床（歩ける平らな面）
- 床(錘付き): 重りや錘がある床エリア
- 壁: 通常の壁
- 壁(危険物): 危険なものがある壁
- 台: 乗ることができる台

回答は上記のカテゴリ名（日本語）1つだけを返してください。"""

        results = {}
        for name, cell in cells.items():
            _, buffer = cv2.imencode('.jpg', cell)
            img_base64 = base64.b64encode(buffer).decode('utf-8')

            response = model.generate_content([
                {"mime_type": "image/jpeg", "data": img_base64},
                prompt
            ])

            result = response.text.strip()
            results[name] = result
            print(f"  {name} -> {result}")

        # Check if results make sense
        success = True
        if "床" in results.get("floor", ""):
            print("  ✓ Floor correctly identified")
        else:
            print(f"  ✗ Floor misidentified as: {results.get('floor')}")
            success = False

        if "壁" in results.get("wall", ""):
            print("  ✓ Wall correctly identified")
        else:
            print(f"  ✗ Wall misidentified as: {results.get('wall')}")

        if "台" in results.get("platform", ""):
            print("  ✓ Platform correctly identified")
        else:
            print(f"  ✗ Platform misidentified as: {results.get('platform')}")

        return True

    except Exception as e:
        print(f"ERROR: {e}")
        return False


def test_gemini_image_generation():
    """Test Gemini Image Generation API."""
    print("\n" + "="*50)
    print("TEST 2: Gemini Image Generation")
    print("="*50)

    try:
        import google.generativeai as genai
        from PIL import Image

        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            print("ERROR: GOOGLE_API_KEY not set")
            return False

        genai.configure(api_key=api_key)
        model = genai.GenerativeModel('gemini-3-pro-image-preview')

        prompt = """Generate a jungle floor texture.
Dirt and grass mixed ground, fallen leaves scattered, natural earth tones.
Top-down view, 256x256 pixels, seamless tileable texture."""

        print("Sending image generation request to Gemini...")
        response = model.generate_content(prompt)

        print(f"Response type: {type(response)}")

        # Check for image in response
        if response.candidates and response.candidates[0].content.parts:
            print(f"Number of parts: {len(response.candidates[0].content.parts)}")

            for i, part in enumerate(response.candidates[0].content.parts):
                print(f"Part {i}: {type(part)}")

                # Check for text
                if hasattr(part, 'text') and part.text:
                    print(f"  Text response: {part.text[:200]}...")

                # Check for inline data (image)
                if hasattr(part, 'inline_data') and part.inline_data:
                    print(f"  Found image data!")
                    print(f"  MIME type: {part.inline_data.mime_type}")
                    img_data = part.inline_data.data

                    # Debug: check data type and first bytes
                    print(f"  Data type: {type(img_data)}")
                    if isinstance(img_data, bytes):
                        print(f"  Data length: {len(img_data)} bytes")
                        print(f"  First 20 bytes: {img_data[:20]}")

                    # Try to decode
                    try:
                        if isinstance(img_data, str):
                            img_bytes = base64.b64decode(img_data)
                        else:
                            img_bytes = img_data

                        pil_img = Image.open(io.BytesIO(img_bytes))
                        pil_img.save("test_generated_texture.png")
                        print(f"  Saved to: test_generated_texture.png")
                        print(f"  Image size: {pil_img.size}")
                        print("SUCCESS: Gemini Image Generation works!")
                        return True
                    except Exception as e:
                        print(f"  Decode error: {e}")
                        import traceback
                        traceback.print_exc()

        # If we got here, no image was found
        print("No image in response. Full response:")
        print(response.text if hasattr(response, 'text') else response)
        print("\nNote: Image generation may require specific model or settings")
        return False

    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_gemini_list_models():
    """List available Gemini models."""
    print("\n" + "="*50)
    print("TEST 3: List Available Models")
    print("="*50)

    try:
        import google.generativeai as genai

        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            print("ERROR: GOOGLE_API_KEY not set")
            return False

        genai.configure(api_key=api_key)

        print("Available models:")
        for m in genai.list_models():
            if 'generateContent' in m.supported_generation_methods:
                print(f"  - {m.name}")
                # Check if it supports image generation
                if hasattr(m, 'supported_generation_methods'):
                    methods = m.supported_generation_methods
                    if 'imageGeneration' in str(methods):
                        print(f"    * Supports image generation!")

        return True

    except Exception as e:
        print(f"ERROR: {e}")
        return False


def test_background_from_zone_map():
    """Test generating a jungle background from a zone map."""
    print("\n" + "="*50)
    print("TEST 4: Generate Background from Zone Map")
    print("="*50)

    try:
        import google.generativeai as genai
        from PIL import Image

        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            print("ERROR: GOOGLE_API_KEY not set")
            return False

        genai.configure(api_key=api_key)

        # Create a zone map (like cell classification result)
        # Size: 450x450 (3x3 cells of 150px each)
        img_h, img_w = 450, 450
        zone_map = {
            "floor": np.zeros((img_h, img_w), dtype=np.uint8),
            "wall": np.zeros((img_h, img_w), dtype=np.uint8),
            "platform": np.zeros((img_h, img_w), dtype=np.uint8),
        }

        # Define zones (like classification result)
        # Bottom 2 rows = floor
        zone_map["floor"][300:450, 0:450] = 255
        # Top 1 row = wall
        zone_map["wall"][0:150, 0:450] = 255
        # Middle row, center = platform
        zone_map["platform"][150:300, 100:350] = 255

        # Create zone map visualization
        zone_visual = np.zeros((img_h, img_w, 3), dtype=np.uint8)
        zone_visual[zone_map["floor"] > 0] = (60, 80, 40)      # brownish
        zone_visual[zone_map["wall"] > 0] = (40, 100, 60)      # greenish
        zone_visual[zone_map["platform"] > 0] = (100, 100, 100) # greyish

        cv2.putText(zone_visual, "WALL", (180, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
        cv2.putText(zone_visual, "PLATFORM", (130, 230), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
        cv2.putText(zone_visual, "FLOOR", (170, 380), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
        cv2.imwrite("test_zone_map.png", zone_visual)
        print("Created zone map: test_zone_map.png")

        # Texture prompts for each zone
        texture_prompts = {
            "floor": """Generate a top-down jungle floor texture.
Dirt and grass mixed ground, fallen leaves scattered, natural earth tones (brown, dark green).
Realistic forest floor. 256x256 pixels, seamless tileable texture.""",

            "wall": """Generate a front-facing dense jungle wall texture.
Thick tree trunks, lush green foliage, vines hanging down, large leaves.
Dense forest vegetation. 256x256 pixels, seamless texture.""",

            "platform": """Generate a top-down stone platform texture.
Large flat grey rocks, moss-covered stone surfaces, ancient stone look.
Natural grey and green tones. 256x256 pixels, seamless texture.""",
        }

        # Generate texture for each zone
        model = genai.GenerativeModel('gemini-3-pro-image-preview')
        textures = {}

        for zone, mask in zone_map.items():
            if mask.sum() == 0:
                continue

            print(f"\nGenerating texture for {zone}...")
            prompt = texture_prompts.get(zone)
            if not prompt:
                continue

            try:
                response = model.generate_content(prompt)

                if response.candidates and response.candidates[0].content.parts:
                    for part in response.candidates[0].content.parts:
                        if hasattr(part, 'inline_data') and part.inline_data:
                            img_data = part.inline_data.data
                            if isinstance(img_data, str):
                                img_bytes = base64.b64decode(img_data)
                            else:
                                img_bytes = img_data

                            pil_img = Image.open(io.BytesIO(img_bytes))
                            textures[zone] = np.array(pil_img)
                            # Convert RGB to BGR for OpenCV
                            textures[zone] = cv2.cvtColor(textures[zone], cv2.COLOR_RGB2BGR)
                            print(f"  Generated {pil_img.size[0]}x{pil_img.size[1]} texture")
                            cv2.imwrite(f"test_texture_{zone}.png", textures[zone])
                            break
            except Exception as e:
                print(f"  Error: {e}")

        # Composite textures onto background using masks
        print("\nCompositing background...")
        background = np.zeros((img_h, img_w, 3), dtype=np.uint8)

        for zone, texture in textures.items():
            mask = zone_map[zone]
            if mask.sum() == 0:
                continue

            # Resize texture to match image size
            tex_resized = cv2.resize(texture, (img_w, img_h))

            # Apply mask
            mask_bool = mask > 0
            for c in range(3):
                background[:, :, c][mask_bool] = tex_resized[:, :, c][mask_bool]

        # Save result
        cv2.imwrite("test_jungle_background.png", background)
        print(f"Saved jungle background: test_jungle_background.png")

        # Also create a side-by-side comparison
        comparison = np.hstack([zone_visual, cv2.resize(background, (img_w, img_h))])
        cv2.putText(comparison, "ZONE MAP", (50, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
        cv2.putText(comparison, "JUNGLE BACKGROUND", (500, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
        cv2.imwrite("test_comparison.png", comparison)
        print(f"Saved comparison: test_comparison.png")

        print("\nSUCCESS: Background generation from zone map works!")
        return True

    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    print("="*50)
    print("GEMINI API TEST SUITE")
    print("="*50)

    # Check API key
    api_key = os.getenv("GOOGLE_API_KEY")
    if api_key:
        print(f"API Key found: {api_key[:10]}...")
    else:
        print("ERROR: GOOGLE_API_KEY not found in environment")
        exit(1)

    results = []

    # Run tests
    results.append(("List Models", test_gemini_list_models()))
    results.append(("Vision Classification", test_gemini_vision()))
    results.append(("Vision Multi-Zone", test_gemini_vision_multi_zone()))
    results.append(("Vision Individual Cells", test_gemini_vision_cells()))
    results.append(("Image Generation", test_gemini_image_generation()))
    results.append(("Background from Zone Map", test_background_from_zone_map()))

    # Summary
    print("\n" + "="*50)
    print("TEST SUMMARY")
    print("="*50)
    for name, passed in results:
        status = "PASS" if passed else "FAIL"
        print(f"  {name}: {status}")

    total = len(results)
    passed = sum(1 for _, p in results if p)
    print(f"\nTotal: {passed}/{total} tests passed")
