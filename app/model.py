import torch
import torch.nn as nn
import torchvision.models as models

class FoodModel(nn.Module):
    def __init__(self):
        super(FoodModel, self).__init__()
        self.backbone = models.resnet18(pretrained=True)
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        
        self.fc = nn.Sequential(
            nn.Linear(num_features + 1, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 4)
        )
    
    def forward(self, image, weight):
        img_features = self.backbone(image)
        combined = torch.cat([img_features, weight], dim=1)
        return self.fc(combined)