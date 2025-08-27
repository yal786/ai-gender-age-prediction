"""
CNN-based model for gender prediction and age estimation from facial images.
Uses transfer learning with pre-trained models like ResNet, EfficientNet, etc.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from typing import Dict, Any, Tuple


class VisualGenderAgeModel(nn.Module):
    """
    Multi-task CNN model for gender prediction and age estimation.
    Uses transfer learning with pre-trained backbone networks.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the visual model.
        
        Args:
            config: Model configuration dictionary
        """
        super(VisualGenderAgeModel, self).__init__()
        
        self.config = config
        self.architecture = config['model']['architecture']
        self.pretrained = config['model']['pretrained']
        self.dropout_rate = config['model']['dropout_rate']
        
        # Initialize backbone
        self.backbone = self._create_backbone()
        
        # Get feature dimension from backbone
        self.feature_dim = self._get_feature_dim()
        
        # Shared feature layers
        self.shared_layers = nn.Sequential(
            nn.Linear(self.feature_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout_rate),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout_rate)
        )
        
        # Gender prediction head (binary classification)
        self.gender_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout_rate),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
        
        # Age estimation head (regression)
        self.age_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout_rate),
            nn.Linear(128, 1)
        )
        
        # Initialize weights
        self._initialize_weights()
    
    def _create_backbone(self) -> nn.Module:
        """Create the backbone network based on configuration."""
        if self.architecture == 'resnet50':
            backbone = models.resnet50(pretrained=self.pretrained)
            # Remove the final classification layer
            backbone = nn.Sequential(*list(backbone.children())[:-1])
        elif self.architecture == 'efficientnet':
            backbone = models.efficientnet_b0(pretrained=self.pretrained)
            # Remove the final classification layer
            backbone.classifier = nn.Identity()
        elif self.architecture == 'mobilenet':
            backbone = models.mobilenet_v2(pretrained=self.pretrained)
            # Remove the final classification layer
            backbone.classifier = nn.Identity()
        else:
            raise ValueError(f"Unsupported architecture: {self.architecture}")
        
        return backbone
    
    def _get_feature_dim(self) -> int:
        """Get the feature dimension from the backbone."""
        if self.architecture == 'resnet50':
            return 2048
        elif self.architecture == 'efficientnet':
            return 1280
        elif self.architecture == 'mobilenet':
            return 1280
        else:
            raise ValueError(f"Unknown feature dimension for {self.architecture}")
    
    def _initialize_weights(self):
        """Initialize weights for the custom layers."""
        for module in [self.shared_layers, self.gender_head, self.age_head]:
            for m in module.modules():
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    if m.bias is not None:
                        nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass of the model.
        
        Args:
            x: Input image tensor [batch_size, 3, height, width]
            
        Returns:
            Dictionary containing gender and age predictions
        """
        # Extract features using backbone
        features = self.backbone(x)
        
        # Flatten features
        if features.dim() > 2:
            features = torch.flatten(features, 1)
        
        # Shared feature processing
        shared_features = self.shared_layers(features)
        
        # Task-specific predictions
        gender_pred = self.gender_head(shared_features)
        age_pred = self.age_head(shared_features)
        
        return {
            'gender': gender_pred.squeeze(-1),  # Remove last dimension for binary classification
            'age': age_pred.squeeze(-1)         # Remove last dimension for regression
        }


class VisualModelFactory:
    """Factory class for creating visual models."""
    
    @staticmethod
    def create_model(config: Dict[str, Any]) -> VisualGenderAgeModel:
        """
        Create a visual model based on configuration.
        
        Args:
            config: Model configuration
            
        Returns:
            Initialized model
        """
        return VisualGenderAgeModel(config)
    
    @staticmethod
    def load_pretrained(model_path: str, config: Dict[str, Any]) -> VisualGenderAgeModel:
        """
        Load a pre-trained model from checkpoint.
        
        Args:
            model_path: Path to the model checkpoint
            config: Model configuration
            
        Returns:
            Loaded model
        """
        model = VisualGenderAgeModel(config)
        
        # Load state dict
        checkpoint = torch.load(model_path, map_location='cpu')
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        
        return model


def calculate_model_size(model: nn.Module) -> Tuple[int, float]:
    """
    Calculate the number of parameters and model size in MB.
    
    Args:
        model: PyTorch model
        
    Returns:
        Tuple of (num_parameters, size_mb)
    """
    num_params = sum(p.numel() for p in model.parameters())
    size_mb = num_params * 4 / (1024 * 1024)  # Assuming float32
    
    return num_params, size_mb


def freeze_backbone(model: VisualGenderAgeModel, freeze: bool = True):
    """
    Freeze or unfreeze the backbone parameters.
    
    Args:
        model: The visual model
        freeze: Whether to freeze the backbone
    """
    for param in model.backbone.parameters():
        param.requires_grad = not freeze


# Example usage and testing
if __name__ == "__main__":
    # Example configuration
    config = {
        'model': {
            'architecture': 'resnet50',
            'pretrained': True,
            'dropout_rate': 0.5
        }
    }
    
    # Create model
    model = VisualModelFactory.create_model(config)
    
    # Test forward pass
    batch_size = 4
    dummy_input = torch.randn(batch_size, 3, 224, 224)
    
    with torch.no_grad():
        output = model(dummy_input)
        print(f"Gender predictions shape: {output['gender'].shape}")
        print(f"Age predictions shape: {output['age'].shape}")
    
    # Calculate model size
    num_params, size_mb = calculate_model_size(model)
    print(f"Model parameters: {num_params:,}")
    print(f"Model size: {size_mb:.2f} MB")
