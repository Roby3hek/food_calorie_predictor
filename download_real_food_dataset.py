"""
Создание датасета для обучения
"""

import os
import pandas as pd
import random
from PIL import Image, ImageDraw, ImageFont
import numpy as np

def create_dataset():
    """Создает синтетический датасет с разнообразными блюдами"""
    
    print("🔄 Создание датасета...")
    os.makedirs('data/images', exist_ok=True)
    
    # Список блюд с их питательной ценностью на 100г
    foods = [
        ('pizza', 266, 11, 10, 33),
        ('pasta', 158, 5.8, 0.9, 30),
        ('burger', 295, 17, 13, 29),
        ('salad', 50, 2, 0.5, 10),
        ('soup', 75, 3, 2, 10),
        ('fish', 206, 22, 12, 0),
        ('chicken', 165, 31, 3.6, 0),
        ('rice', 130, 2.7, 0.3, 28),
        ('bread', 265, 9, 3, 48),
        ('ice_cream', 207, 3.5, 11, 24),
        ('steak', 271, 25, 19, 0),
        ('sushi', 120, 3, 0.5, 27),
        ('taco', 226, 11, 14, 21),
        ('sandwich', 250, 12, 10, 28),
        ('omelette', 154, 11, 11, 1),
        ('pancake', 227, 6, 9, 30),
    ]
    
    # Цвета для разных категорий
    colors = {
        'pizza': [(200, 100, 50), (230, 150, 80)],
        'pasta': [(240, 200, 150), (200, 180, 130)],
        'burger': [(180, 120, 60), (200, 140, 80)],
        'salad': [(50, 180, 50), (80, 200, 80)],
        'soup': [(200, 180, 100), (180, 160, 80)],
        'fish': [(150, 150, 180), (170, 170, 200)],
        'chicken': [(220, 200, 180), (200, 180, 160)],
        'rice': [(240, 240, 220), (220, 220, 200)],
        'bread': [(200, 180, 150), (180, 160, 130)],
        'ice_cream': [(240, 200, 220), (220, 180, 200)],
        'steak': [(150, 80, 50), (170, 100, 70)],
        'sushi': [(200, 180, 150), (180, 160, 130)],
        'taco': [(200, 160, 100), (180, 140, 80)],
        'sandwich': [(200, 180, 160), (180, 160, 140)],
        'omelette': [(240, 210, 150), (220, 190, 130)],
        'pancake': [(200, 180, 150), (180, 160, 130)],
    }
    
    labels = []
    
    for food_name, cal, prot, fat, carbs in foods:
        food_colors = colors.get(food_name, [(200, 200, 200)])
        
        for i in range(50):  # 50 изображений на категорию
            # Случайный цвет
            bg = random.choice(food_colors)
            bg = tuple(min(255, max(0, c + random.randint(-30, 30))) for c in bg)
            
            img = Image.new('RGB', (224, 224), color=bg)
            d = ImageDraw.Draw(img)
            
            # Рисуем фигуры
            shape = random.choice(['circle', 'rectangle', 'triangle'])
            if shape == 'circle':
                d.ellipse([30, 30, 194, 194], outline=(255, 255, 255), width=3)
            elif shape == 'rectangle':
                d.rectangle([20, 20, 204, 204], outline=(255, 255, 255), width=3)
            else:
                d.polygon([(112, 30), (30, 194), (194, 194)], outline=(255, 255, 255), width=3)
            
            # Текст
            try:
                font = ImageFont.truetype("arial.ttf", 28)
            except:
                font = ImageFont.load_default()
            d.text((50, 100), food_name, fill=(255, 255, 255), font=font)
            
            # Сохраняем
            filename = f"{food_name}_{i:04d}.jpg"
            filepath = os.path.join('data/images', filename)
            img.save(filepath, 'JPEG', quality=85)
            
            # Добавляем вариацию
            var = random.uniform(0.8, 1.2)
            labels.append({
                'image': filename,
                'category': food_name,
                'calories': round(cal * var, 1),
                'protein': round(prot * var, 1),
                'fat': round(fat * var, 1),
                'carbs': round(carbs * var, 1)
            })
    
    # Сохраняем
    df = pd.DataFrame(labels)
    df.to_csv('data/labels.csv', index=False)
    print(f"\n✅ Создано {len(df)} изображений!")
    print(f"📊 Категорий: {df['category'].nunique()}")
    print(f"📊 Всего изображений: {len(df)}")
    return df

if __name__ == "__main__":
    create_dataset()
    print("\n✅ Готово! Теперь запустите: python train_model.py")