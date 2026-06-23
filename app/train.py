import torch
import torch.optim as optim
from tqdm import tqdm
import matplotlib.pyplot as plt
import os

def train_model(data_dir='data', labels_file='data/labels.csv', epochs=20):
    from .data_loader import create_dataloaders
    from .model import FoodModel
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_loader, val_loader = create_dataloaders(data_dir, labels_file)
    
    model = FoodModel().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = torch.nn.MSELoss()
    
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    
    for epoch in range(epochs):
        # Train
        model.train()
        train_loss = 0
        for images, weights, targets in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} Train"):
            images, weights, targets = images.to(device), weights.to(device), targets.to(device)
            optimizer.zero_grad()
            outputs = model(images, weights)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)
        train_losses.append(train_loss)
        
        # Val
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for images, weights, targets in val_loader:
                images, weights, targets = images.to(device), weights.to(device), targets.to(device)
                outputs = model(images, weights)
                loss = criterion(outputs, targets)
                val_loss += loss.item()
        val_loss /= len(val_loader)
        val_losses.append(val_loss)
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), 'models/best_model.pth')
        
        print(f"Epoch {epoch+1}: Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
    
    # Plot
    plt.figure()
    plt.plot(train_losses, label='Train')
    plt.plot(val_losses, label='Val')
    plt.legend()
    plt.savefig('loss_plot.png')
    plt.close()
    
    return model