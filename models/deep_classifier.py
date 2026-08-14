import torch
import torch.nn as nn
import timm

class CBAM(nn.Module):
    """Convolutional Block Attention Module"""
    def __init__(self, channels, reduction=16):
        super().__init__()
        # Channel Attention
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False)
        )
        self.sigmoid = nn.Sigmoid()
        
        # Spatial Attention
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3, bias=False)

    def forward(self, x):
        # Channel Attention
        avg_out = self.fc(self.avg_pool(x).view(x.size(0), -1))
        max_out = self.fc(self.max_pool(x).view(x.size(0), -1))
        out = avg_out + max_out
        out = self.sigmoid(out).view(x.size(0), x.size(1), 1, 1)
        x = x * out
        
        # Spatial Attention
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        spatial_out = torch.cat([avg_out, max_out], dim=1)
        spatial_out = self.sigmoid(self.conv(spatial_out))
        x = x * spatial_out
        
        return x

class DeepGlaucomaClassifier(nn.Module):
    def __init__(self, backbone_name="efficientnet_b3", pretrained=True):
        super().__init__()
        # Load backbone without classification head
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0)
        
        # Get number of features
        dummy_input = torch.zeros(1, 3, 224, 224)
        with torch.no_grad():
            features = self.backbone.forward_features(dummy_input)
        num_features = features.size(1)
        
        # Attention Module
        self.attention = CBAM(num_features)
        
        # Global Pool
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        
        # Classification Head
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.4),
            nn.Linear(num_features, 128),
            nn.ReLU(),
            nn.Linear(128, 2) # Healthy vs Glaucoma (or Glaucoma Suspect)
        )

    def forward(self, x):
        # Extract features
        features = self.backbone.forward_features(x)
        
        # Apply Attention
        attended_features = self.attention(features)
        
        # Global Average Pooling
        embeddings = self.global_pool(attended_features)
        embeddings = torch.flatten(embeddings, 1)
        
        # Classification
        logits = self.classifier(embeddings)
        probs = torch.softmax(logits, dim=1)
        
        # Return both probabilities and embeddings for fusion
        return probs, embeddings
