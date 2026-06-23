import os
from app.train import train_model

os.makedirs('models', exist_ok=True)

if not os.path.exists('data/labels.csv'):
    print("⚠️ Сначала создайте датасет:")
    print("python download_real_food_dataset.py")
    exit()

print("🚀 Начинаем обучение...")
train_model(epochs=20)
print("✅ Обучение завершено!")