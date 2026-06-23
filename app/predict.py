import torch
from PIL import Image
import torchvision.transforms as transforms
from .model import FoodModel

class FoodPredictor:
    def __init__(self, model_path='models/best_model.pth'):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = FoodModel().to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def predict(self, image_path, weight_grams=200):
        img = Image.open(image_path).convert('RGB')
        img = self.transform(img).unsqueeze(0).to(self.device)
        weight = torch.tensor([[weight_grams]], dtype=torch.float32).to(self.device)
        
        with torch.no_grad():
            output = self.model(img, weight).cpu().numpy()[0]
        
        return {
            'calories': float(output[0]),
            'protein': float(output[1]),
            'fat': float(output[2]),
            'carbs': float(output[3])
        }