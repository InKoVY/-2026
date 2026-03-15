import os
from typing import List, Dict, Any

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

from config import MODEL_PATH


class GarbageClassifier:
    """
    Классификатор 3 классов:
    - construction
    - garbage
    - other
    """

    # Значение по умолчанию; после загрузки модели будет подменено из checkpoint
    CLASSES = ['construction', 'garbage', 'other']

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.loaded = False

    def _build_model(self, num_classes: int):
        model = models.resnet18(weights=None)
        num_features = model.fc.in_features

        model.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
        return model

    def load_model(self) -> bool:
        """Загружает checkpoint модели из MODEL_PATH."""
        if not os.path.exists(MODEL_PATH):
            print(f"⚠️ Модель не найдена: {MODEL_PATH}")
            print("   Сначала обучи модель: python train_classifier.py")
            return False

        try:
            checkpoint = torch.load(MODEL_PATH, map_location=self.device)

            # Новый формат: checkpoint = {"model_state", "classes", ...}
            if isinstance(checkpoint, dict) and "model_state" in checkpoint:
                classes = checkpoint.get("classes", self.CLASSES)
                self.CLASSES = classes

                self.model = self._build_model(len(self.CLASSES))
                self.model.load_state_dict(checkpoint["model_state"])
            else:
                # Поддержка старого формата (если вдруг сохранили только state_dict)
                self.model = self._build_model(len(self.CLASSES))
                self.model.load_state_dict(checkpoint)

            self.model = self.model.to(self.device)
            self.model.eval()
            self.loaded = True

            print(f"✅ Классификатор загружен ({self.device})")
            print(f"   Классы: {self.CLASSES}")
            return True

        except Exception as e:
            print(f"❌ Ошибка загрузки модели: {e}")
            return False

    def classify(self, image_path: str) -> Dict[str, Any]:
        """Классифицирует изображение."""
        if not self.loaded:
            return {
                'class': 'error',
                'confidence': 0,
                'error': 'Модель не загружена'
            }

        try:
            image = Image.open(image_path).convert('RGB')
            input_tensor = self.transform(image)
            input_batch = input_tensor.unsqueeze(0).to(self.device)

            with torch.no_grad():
                output = self.model(input_batch)
                probabilities = torch.softmax(output, dim=1)[0]

            probs_dict = {
                cls: float(probabilities[i])
                for i, cls in enumerate(self.CLASSES)
            }

            predicted_idx = torch.argmax(probabilities).item()
            predicted_class = self.CLASSES[predicted_idx]
            confidence = float(probabilities[predicted_idx])

            print(f"   🔍 Классификация: {predicted_class} ({confidence:.1%})")

            return {
                'class': predicted_class,
                'confidence': confidence,
                'probabilities': probs_dict
            }

        except FileNotFoundError:
            return {
                'class': 'error',
                'confidence': 0,
                'error': f'Файл не найден: {image_path}'
            }
        except Exception as e:
            return {
                'class': 'error',
                'confidence': 0,
                'error': str(e)
            }

    def get_class_name_ru(self, class_key: str) -> str:
        names = {
            'garbage': '🗑️ Свалка/Мусор',
            'construction': '🏗️ Стройматериалы',
            'other': '❓ Другое',
            'error': '❌ Ошибка'
        }
        return names.get(class_key, class_key)


classifier = GarbageClassifier()


if __name__ == "__main__":
    print("=" * 70)
    print("🧪 ТЕСТИРОВАНИЕ КЛАССИФИКАТОРА")
    print("=" * 70)

    if not classifier.load_model():
        print("❌ Не удалось загрузить модель")
        exit()

    test_folder = "temp"
    if not os.path.exists(test_folder):
        print(f"❌ Папка '{test_folder}' не найдена")
        exit()

    image_extensions = ('.jpg', '.jpeg', '.png', '.webp', '.bmp')
    image_files = [f for f in os.listdir(test_folder) if f.lower().endswith(image_extensions)]

    if not image_files:
        print("⚠️ Нет тестовых изображений")
        exit()

    for filename in image_files:
        image_path = os.path.join(test_folder, filename)
        print(f"\n📸 {filename}")
        result = classifier.classify(image_path)
        print(result)