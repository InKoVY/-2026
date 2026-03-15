import os
import shutil
import time
import random

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

from config import MODEL_PATH

DATA_DIR = "dataset"
BATCH_SIZE = 16
NUM_EPOCHS = 10
LEARNING_RATE = 0.001


def check_dataset():
    print("=" * 70)
    print("📂 ПРОВЕРКА ДАТАСЕТА")
    print("=" * 70)

    if not os.path.exists(DATA_DIR):
        print(f"❌ Папка '{DATA_DIR}' не найдена")
        return False

    required_folders = ['garbage', 'construction', 'other']
    missing = []

    for folder in required_folders:
        path = os.path.join(DATA_DIR, folder)
        if not os.path.exists(path):
            missing.append(folder)
        else:
            count = len([
                f for f in os.listdir(path)
                if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp'))
            ])
            print(f"   {folder}: {count} фото")

    if missing:
        print(f"❌ Отсутствуют папки: {missing}")
        return False

    return True


def split_dataset(data_dir, train_ratio=0.8):
    train_dir = os.path.join(data_dir, 'train')
    val_dir = os.path.join(data_dir, 'val')

    if os.path.exists(train_dir):
        shutil.rmtree(train_dir)
    if os.path.exists(val_dir):
        shutil.rmtree(val_dir)

    os.makedirs(train_dir, exist_ok=True)
    os.makedirs(val_dir, exist_ok=True)

    for class_name in ['garbage', 'construction', 'other']:
        src_dir = os.path.join(data_dir, class_name)
        if not os.path.exists(src_dir):
            continue

        os.makedirs(os.path.join(train_dir, class_name), exist_ok=True)
        os.makedirs(os.path.join(val_dir, class_name), exist_ok=True)

        files = [
            f for f in os.listdir(src_dir)
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp', '.webp'))
        ]

        random.shuffle(files)
        split_idx = int(len(files) * train_ratio)
        train_files = files[:split_idx]
        val_files = files[split_idx:]

        for f in train_files:
            shutil.copy(os.path.join(src_dir, f), os.path.join(train_dir, class_name, f))

        for f in val_files:
            shutil.copy(os.path.join(src_dir, f), os.path.join(val_dir, class_name, f))

        print(f"   {class_name}: {len(train_files)} train, {len(val_files)} val")


def prepare_data():
    train_transforms = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    val_transforms = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_dir = os.path.join(DATA_DIR, 'train')
    val_dir = os.path.join(DATA_DIR, 'val')

    if not os.path.exists(train_dir) or not os.path.exists(val_dir):
        print("📂 Разделяю данные на train/val...")
        split_dataset(DATA_DIR, train_ratio=0.8)

    train_dataset = datasets.ImageFolder(train_dir, transform=train_transforms)
    val_dataset = datasets.ImageFolder(val_dir, transform=val_transforms)

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    print(f"📈 Train: {len(train_dataset)}")
    print(f"📈 Val: {len(val_dataset)}")
    print(f"📂 Classes: {train_dataset.classes}")

    return train_loader, val_loader, train_dataset.classes


def create_model(num_classes):
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

    for param in model.parameters():
        param.requires_grad = False

    for param in model.layer4.parameters():
        param.requires_grad = True

    num_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(num_features, 256),
        nn.ReLU(),
        nn.Dropout(0.3),
        nn.Linear(256, num_classes),
    )
    return model


def train_model(model, train_loader, val_loader, device, classes):
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.1)

    best_accuracy = 0.0

    for epoch in range(NUM_EPOCHS):
        print(f"\n📅 Эпоха {epoch + 1}/{NUM_EPOCHS}")
        start_time = time.time()

        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0

        for batch_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()

        train_acc = train_correct / train_total
        train_loss /= max(len(train_loader), 1)

        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        val_acc = val_correct / val_total
        val_loss /= max(len(val_loader), 1)

        print(f"   Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.1%}")
        print(f"   Val Loss:   {val_loss:.4f} | Val Acc:   {val_acc:.1%}")

        if val_acc > best_accuracy:
            best_accuracy = val_acc
            os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
            checkpoint = {
                "model_state": model.state_dict(),
                "classes": classes,
                "best_accuracy": best_accuracy,
            }
            torch.save(checkpoint, MODEL_PATH)
            print(f"   💾 Сохранена лучшая модель ({best_accuracy:.1%})")

        scheduler.step()
        print(f"   ⏱️ Эпоха за {time.time() - start_time:.1f} сек")

    return best_accuracy


def main():
    print("=" * 70)
    print("🚀 ОБУЧЕНИЕ КЛАССИФИКАТОРА")
    print("=" * 70)

    if not check_dataset():
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🖥️ Устройство: {device}")

    train_loader, val_loader, classes = prepare_data()
    model = create_model(num_classes=len(classes))

    best_acc = train_model(model, train_loader, val_loader, device, classes)

    print("\n🎉 ОБУЧЕНИЕ ЗАВЕРШЕНО")
    print(f"Лучшая точность: {best_acc:.1%}")
    print(f"Модель сохранена: {MODEL_PATH}")


if __name__ == "__main__":
    main()