from PIL import Image
import numpy as np
import os


class AIDetector:
    """
    Жёсткий AI-детектор.

    Логика:
    - confidence >= 0.80 -> считаем AI, отклоняем
    - 0.45 <= confidence < 0.80 -> подозрение, отправляем админу
    - < 0.45 -> считаем фото скорее реальным
    """

    AI_SIGNATURES = [
        'midjourney',
        'dall-e', 'dalle', 'dall·e',
        'stable diffusion', 'stablediffusion',
        'novelai',
        'leonardo.ai',
        'craiyon',
        'generated',
        'ai art',
        'artificial intelligence',
        'machine learning',
        'text-to-image',
        'neural network',
    ]

    AI_SIZES = [
        (512, 512),
        (768, 768),
        (1024, 1024),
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
            image = Image.open(image_path)

            # 1. Метаданные
            metadata_result = self._check_metadata(image)
            if metadata_result['suspicious']:
                reasons.extend(metadata_result['reasons'])
                ai_score += 0.70

            # 2. EXIF / камера
            exif = image._getexif()

            if exif is None:
                # ЖЁСТКО: отсутствие EXIF сильно повышает риск
                ai_score += 0.35
                reasons.append("❌ Нет EXIF-данных (сильный признак подозрительности)")
            else:
                has_camera_data = (
                    exif.get(272) is not None or  # Model
                    exif.get(271) is not None     # Make
                )

                if not has_camera_data:
                    ai_score += 0.30
                    reasons.append("❌ Нет модели/производителя камеры в EXIF")

            # 3. Размеры, типичные для AI
            size = image.size
            if size in self.AI_SIZES:
                ai_score += 0.30
                reasons.append(f"📏 Типичный размер AI: {size[0]}×{size[1]}")

            width, height = size
            aspect_ratio = width / max(height, 1)

            if 0.95 < aspect_ratio < 1.05 and width >= 512 and height >= 512:
                ai_score += 0.15
                reasons.append("📐 Квадратное изображение большого размера")

            # 4. Артефакты картинки
            artifacts_result = self._analyze_artifacts(image)
            if artifacts_result['suspicious']:
                reasons.extend(artifacts_result['reasons'])
                ai_score += artifacts_result['score']

            confidence = min(ai_score, 1.0)

            # ЖЁСТКИЙ AI
            is_ai = confidence >= 0.80

            # Подозрение (для админа)
            suspicious = 0.45 <= confidence < 0.80

            result = {
                'is_ai_generated': is_ai,
                'suspicious': suspicious,
                'confidence': confidence,
                'reasons': reasons if reasons else ['✅ Признаков AI не обнаружено']
            }

            if is_ai:
                status = "🤖 AI-генерация"
            elif suspicious:
                status = "⚠️ Подозрение на AI"
            else:
                status = "📸 Скорее реальное фото"

            print(f"   🔍 AI-детектор: {status} ({confidence:.0%})")
            if reasons:
                print(f"      Причины: {', '.join(reasons[:3])}")

            return result

        except FileNotFoundError:
            return {
                'is_ai_generated': False,
                'suspicious': False,
                'confidence': 0,
                'reasons': ['Ошибка: файл не найден']
            }
        except Exception as e:
            print(f"   ❌ Ошибка AI-детектора: {e}")
            return {
                'is_ai_generated': False,
                'suspicious': False,
                'confidence': 0,
                'reasons': [f'Ошибка анализа: {e}']
            }

    def _check_metadata(self, image: Image) -> dict:
        suspicious = False
        reasons = []
        info = image.info

        for _, value in info.items():
            if isinstance(value, str):
                value_lower = value.lower()
                for signature in self.AI_SIGNATURES:
                    if signature in value_lower:
                        suspicious = True
                        reasons.append(f"🔍 Найдено в метаданных: '{signature}'")
                        break

        return {'suspicious': suspicious, 'reasons': reasons}

    def _analyze_artifacts(self, image: Image) -> dict:
        suspicious = False
        reasons = []
        score = 0.0

        try:
            small_image = image.resize((256, 256))
            img_array = np.array(small_image.convert('RGB'))

            # 1. Градиенты
            gradient_x = np.abs(np.diff(img_array.astype(float), axis=1))
            gradient_y = np.abs(np.diff(img_array.astype(float), axis=0))
            avg_gradient = (np.mean(gradient_x) + np.mean(gradient_y)) / 2

            if avg_gradient < 6:
                suspicious = True
                score += 0.20
                reasons.append(f"🎨 Слишком гладкое изображение (градиент: {avg_gradient:.1f})")

            # 2. Палитра
            pixels = img_array.reshape(-1, 3)
            unique_colors = len(np.unique(pixels, axis=0))
            total_pixels = pixels.shape[0]
            color_ratio = unique_colors / max(total_pixels, 1)

            if color_ratio < 0.15:
                suspicious = True
                score += 0.15
                reasons.append(f"🎨 Ограниченная палитра ({unique_colors} цветов из {total_pixels})")

            # 3. Стандартное отклонение
            std_dev = np.std(img_array)
            if std_dev < 35:
                suspicious = True
                score += 0.10
                reasons.append(f"📊 Низкое стандартное отклонение ({std_dev:.1f})")

        except Exception as e:
            print(f"      ⚠️ Ошибка анализа артефактов: {e}")

        return {
            'suspicious': suspicious,
            'reasons': reasons,
            'score': score
        }


ai_detector = AIDetector()


if __name__ == "__main__":
    print("=" * 70)
    print("🧪 ТЕСТИРОВАНИЕ AI-ДЕТЕКТОРА")
    print("=" * 70)

    test_folder = "temp"
    if not os.path.exists(test_folder):
        print("❌ Папка temp не найдена")
        exit()

    image_extensions = ('.jpg', '.jpeg', '.png', '.webp', '.bmp')
    image_files = [f for f in os.listdir(test_folder) if f.lower().endswith(image_extensions)]

    if not image_files:
        print("⚠️ В temp нет изображений")
        exit()

    for filename in image_files:
        image_path = os.path.join(test_folder, filename)
        print(f"\n📸 {filename}")
        result = ai_detector.detect(image_path)
        print(result)
