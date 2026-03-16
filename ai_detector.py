from PIL import Image, ImageFilter
import numpy as np
import os


class AIDetector:
    """
    Усиленный AI-детектор БЕЗ CLIP.

    Использует:
    1. metadata signatures
    2. EXIF camera
    3. resolution analysis
    4. gradient analysis
    5. color statistics
    6. FFT frequency analysis
    7. sensor noise

    Интерпретация:
    - confidence >= 0.75 -> AI
    - 0.40 <= confidence < 0.75 -> подозрение
    - < 0.40 -> скорее реальное фото
    """

    AI_SIGNATURES = [
        "midjourney",
        "dall-e", "dalle", "dall·e",
        "stable diffusion", "stablediffusion",
        "novelai",
        "leonardo.ai",
        "craiyon",
        "generated",
        "ai art",
        "artificial intelligence",
        "machine learning",
        "text-to-image",
        "neural network",
    ]

    AI_SIZES = [
        (512, 512),
        (768, 768),
        (1024, 1024),
        (1536, 1536),
        (512, 768),
        (768, 512),
        (1456, 816),
        (816, 1456),
        (1792, 1024),
        (1024, 1792),
    ]

    def __init__(self):
        self.loaded = True

    def detect(self, image_path: str) -> dict:
        reasons = []
        ai_score = 0.0

        try:
            image = Image.open(image_path).convert("RGB")

            # 1. Метаданные
            metadata_result = self._check_metadata(image)
            if metadata_result["suspicious"]:
                reasons.extend(metadata_result["reasons"])
                ai_score += metadata_result["score"]

            # 2. EXIF / camera
            exif_result = self._check_exif_camera(image)
            if exif_result["suspicious"]:
                reasons.extend(exif_result["reasons"])
                ai_score += exif_result["score"]

            # 3. Resolution
            resolution_result = self._analyze_resolution(image)
            if resolution_result["suspicious"]:
                reasons.extend(resolution_result["reasons"])
                ai_score += resolution_result["score"]

            # 4. Gradient analysis
            gradient_result = self._analyze_gradients(image)
            if gradient_result["suspicious"]:
                reasons.extend(gradient_result["reasons"])
                ai_score += gradient_result["score"]

            # 5. Color statistics
            color_result = self._analyze_color_statistics(image)
            if color_result["suspicious"]:
                reasons.extend(color_result["reasons"])
                ai_score += color_result["score"]

            # 6. FFT frequency analysis
            fft_result = self._analyze_fft(image)
            if fft_result["suspicious"]:
                reasons.extend(fft_result["reasons"])
                ai_score += fft_result["score"]

            # 7. Sensor noise
            noise_result = self._analyze_sensor_noise(image)
            if noise_result["suspicious"]:
                reasons.extend(noise_result["reasons"])
                ai_score += noise_result["score"]

            confidence = min(max(ai_score, 0.0), 1.0)

            is_ai = confidence >= 0.75
            suspicious = 0.40 <= confidence < 0.75

            result = {
                "is_ai_generated": is_ai,
                "suspicious": suspicious,
                "confidence": confidence,
                "reasons": reasons if reasons else ["✅ Признаков AI не обнаружено"]
            }

            if is_ai:
                status = "🤖 AI генерация"
            elif suspicious:
                status = "⚠️ Подозрение на AI"
            else:
                status = "📸 Скорее реальное фото"

            print(f"   🔍 AI-детектор: {status} ({confidence:.0%})")
            if reasons:
                print(f"      Причины: {', '.join(reasons[:4])}")

            return result

        except FileNotFoundError:
            return {
                "is_ai_generated": False,
                "suspicious": False,
                "confidence": 0.0,
                "reasons": ["Ошибка: файл не найден"]
            }
        except Exception as e:
            print(f"   ❌ Ошибка AI-детектора: {e}")
            return {
                "is_ai_generated": False,
                "suspicious": False,
                "confidence": 0.0,
                "reasons": [f"Ошибка анализа: {e}"]
            }

    # ======================================================
    # 1. METADATA SIGNATURES
    # ======================================================
    def _check_metadata(self, image: Image) -> dict:
        suspicious = False
        reasons = []
        score = 0.0

        info = image.info
        for _, value in info.items():
            if isinstance(value, str):
                value_lower = value.lower()
                for signature in self.AI_SIGNATURES:
                    if signature in value_lower:
                        suspicious = True
                        score += 0.75
                        reasons.append(f"🔍 Найдено в метаданных: '{signature}'")
                        break

        return {
            "suspicious": suspicious,
            "reasons": reasons,
            "score": min(score, 0.75)
        }

    # ======================================================
    # 2. EXIF CAMERA
    # ======================================================
    def _check_exif_camera(self, image: Image) -> dict:
        suspicious = False
        reasons = []
        score = 0.0

        try:
            exif = image.getexif()
        except Exception:
            exif = None

        if exif is None or len(exif) == 0:
            suspicious = True
            score += 0.30
            reasons.append("⚠️ EXIF отсутствует")
            return {
                "suspicious": suspicious,
                "reasons": reasons,
                "score": score
            }

        has_make = exif.get(271) is not None   # Make
        has_model = exif.get(272) is not None  # Model
        has_datetime = exif.get(36867) is not None or exif.get(306) is not None

        if has_make and has_model:
            score -= 0.15
            reasons.append("📷 Найдена модель камеры")
        else:
            suspicious = True
            score += 0.20
            reasons.append("⚠️ Нет данных камеры")

        if not has_datetime:
            suspicious = True
            score += 0.08
            reasons.append("⚠️ Нет даты съёмки")

        exif_keys = list(exif.keys()) if exif else []
        if len(exif_keys) < 5:
            suspicious = True
            score += 0.12
            reasons.append("⚠️ Слишком мало EXIF-полей")

        return {
            "suspicious": suspicious or score > 0,
            "reasons": reasons,
            "score": score
        }

    # ======================================================
    # 3. RESOLUTION ANALYSIS
    # ======================================================
    def _analyze_resolution(self, image: Image) -> dict:
        suspicious = False
        reasons = []
        score = 0.0

        size = image.size
        width, height = size

        if size in self.AI_SIZES:
            suspicious = True
            score += 0.25
            reasons.append(f"📏 Типичный размер AI: {width}×{height}")

        aspect_ratio = width / max(height, 1)

        if 0.95 < aspect_ratio < 1.05 and width >= 512:
            suspicious = True
            score += 0.10
            reasons.append("📐 Квадратное изображение")

        if width in [512, 768, 1024, 1536, 2048] and height in [512, 768, 1024, 1536, 2048]:
            suspicious = True
            score += 0.08
            reasons.append("📏 Подозрительно идеальное разрешение")

        return {
            "suspicious": suspicious,
            "reasons": reasons,
            "score": score
        }

    # ======================================================
    # 4. GRADIENT ANALYSIS
    # ======================================================
    def _analyze_gradients(self, image: Image) -> dict:
        suspicious = False
        reasons = []
        score = 0.0

        try:
            small = image.resize((256, 256))
            img_array = np.array(small.convert("RGB")).astype(float)

            gradient_x = np.abs(np.diff(img_array, axis=1))
            gradient_y = np.abs(np.diff(img_array, axis=0))
            avg_gradient = (np.mean(gradient_x) + np.mean(gradient_y)) / 2

            if avg_gradient < 6:
                suspicious = True
                score += 0.15
                reasons.append("🎨 Слишком гладкое изображение")

            gray = np.mean(img_array, axis=2)
            lap = np.abs(np.diff(gray, axis=0)).mean() + np.abs(np.diff(gray, axis=1)).mean()

            if lap < 8:
                suspicious = True
                score += 0.08
                reasons.append("🖼 Подозрительно сглаженная структура")

        except Exception as e:
            print(f"      ⚠️ Gradient analysis error: {e}")

        return {
            "suspicious": suspicious,
            "reasons": reasons,
            "score": score
        }

    # ======================================================
    # 5. COLOR STATISTICS
    # ======================================================
    def _analyze_color_statistics(self, image: Image) -> dict:
        suspicious = False
        reasons = []
        score = 0.0

        try:
            small = image.resize((256, 256))
            img_array = np.array(small.convert("RGB"))

            pixels = img_array.reshape(-1, 3)
            unique_colors = len(np.unique(pixels, axis=0))
            total_pixels = pixels.shape[0]
            color_ratio = unique_colors / max(total_pixels, 1)

            if color_ratio < 0.15:
                suspicious = True
                score += 0.10
                reasons.append("🎨 Ограниченная цветовая палитра")

            std_dev = np.std(img_array)
            if std_dev < 35:
                suspicious = True
                score += 0.10
                reasons.append("📊 Низкое стандартное отклонение")

            hist, _ = np.histogram(img_array.flatten(), bins=256, range=(0, 255), density=True)
            hist = hist[hist > 0]
            entropy = -np.sum(hist * np.log2(hist))

            if entropy < 6.5:
                suspicious = True
                score += 0.08
                reasons.append(f"📉 Низкая энтропия изображения ({entropy:.2f})")

        except Exception as e:
            print(f"      ⚠️ Color analysis error: {e}")

        return {
            "suspicious": suspicious,
            "reasons": reasons,
            "score": score
        }

    # ======================================================
    # 6. FFT FREQUENCY ANALYSIS
    # ======================================================
    def _analyze_fft(self, image: Image) -> dict:
        suspicious = False
        reasons = []
        score = 0.0

        try:
            gray = np.array(image.convert("L").resize((256, 256))).astype(float)

            fft = np.fft.fft2(gray)
            fft_shift = np.fft.fftshift(fft)
            magnitude = np.log(np.abs(fft_shift) + 1)

            h, w = magnitude.shape
            ch, cw = h // 2, w // 2

            center = magnitude[ch-8:ch+8, cw-8:cw+8]
            center_energy = np.mean(center)
            total_energy = np.mean(magnitude)

            ratio = center_energy / max(total_energy, 1e-6)

            if ratio > 1.8:
                suspicious = True
                score += 0.20
                reasons.append("🧠 FFT паттерн AI")

        except Exception as e:
            print(f"      ⚠️ FFT analysis error: {e}")

        return {
            "suspicious": suspicious,
            "reasons": reasons,
            "score": score
        }

    # ======================================================
    # 7. SENSOR NOISE
    # ======================================================
    def _analyze_sensor_noise(self, image: Image) -> dict:
        suspicious = False
        reasons = []
        score = 0.0

        try:
            img = np.array(image.convert("L"))
            blurred = image.convert("L").filter(ImageFilter.GaussianBlur(radius=1.5))
            blur_arr = np.array(blurred).astype(float)
            noise = img.astype(float) - blur_arr
            noise_std = np.std(noise)

            if noise_std < 3.0:
                suspicious = True
                score += 0.15
                reasons.append(f"📉 Низкий сенсорный шум ({noise_std:.2f})")

        except Exception as e:
            print(f"      ⚠️ Sensor noise analysis error: {e}")

        return {
            "suspicious": suspicious,
            "reasons": reasons,
            "score": score
        }


ai_detector = AIDetector()


if __name__ == "__main__":
    print("=" * 60)
    print("ТЕСТ AI ДЕТЕКТОРА")
    print("=" * 60)

    test_folder = "temp"

    if not os.path.exists(test_folder):
        print("Папка temp не найдена")
        exit()

    image_extensions = ('.jpg', '.jpeg', '.png', '.webp', '.bmp')
    image_files = [
        f for f in os.listdir(test_folder)
        if f.lower().endswith(image_extensions)
    ]

    for filename in image_files:
        path = os.path.join(test_folder, filename)
        print(f"\n{filename}")
        result = ai_detector.detect(path)
        print(result)