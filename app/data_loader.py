import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms as transforms
import random

class FoodDataset(Dataset):
    def __init__(self, data_dir, labels_file):
        self.data_dir = data_dir
        self.labels_df = pd.read_csv(labels_file)
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
    def __len__(self):
        return len(self.labels_df)
    
    def __getitem__(self, idx):
        row = self.labels_df.iloc[idx]
        img_path = os.path.join(self.data_dir, 'images', row['image'])
        
        try:
            img = Image.open(img_path).convert('RGB')
        except:
            img = Image.new('RGB', (224, 224), color=(128, 128, 128))
        
        img = self.transform(img)
        
        weight = random.uniform(100, 300)
        weight_factor = weight / 100.0
        
        labels = torch.tensor([
            row['calories'] * weight_factor,
            row['protein'] * weight_factor,
            row['fat'] * weight_factor,
            row['carbs'] * weight_factor
        ], dtype=torch.float32)
        
        return img, torch.tensor([weight], dtype=torch.float32), labels

def create_dataloaders(data_dir, labels_file, batch_size=16):
    dataset = FoodDataset(data_dir, labels_file)
    size = len(dataset)
    train_size = int(size * 0.8)
    val_size = size - train_size
    train_ds, val_ds = torch.utils.data.random_split(dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader