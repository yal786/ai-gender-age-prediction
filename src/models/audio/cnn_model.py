"""
CNN-based model for gender prediction and age estimation from audio features.
Processes mel-spectrogram features using 1D and 2D convolutions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, List, Tuple


class AudioGenderAgeModel(nn.Module):
    """
    Multi-task CNN model for gender prediction and age estimation from audio.
    Processes mel-spectrogram features using convolutional layers.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the audio model.
        
        Args:
            config: Model configuration dictionary
        """
        super(AudioGenderAgeModel, self).__init__()
        
        self.config = config
        self.input_features = config['model']['input_features']  # n_mels
        self.sequence_length = config['model']['sequence_length']  # time steps
        self.dropout_rate = config['model']['dropout_rate']
        
        # Convolutional layers for feature extraction
        self.conv_layers = self._create_conv_layers()
        
        # Calculate the output size after convolutions
        self.conv_output_size = self._calculate_conv_output_size()
        
        # Shared dense layers
        self.shared_layers = self._create_shared_layers()
        
        # Task-specific heads
        self.gender_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout_rate),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
        
        self.age_head = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout_rate),
            nn.Linear(128, 1)
        )
        
        # Initialize weights
        self._initialize_weights()
    
    def _create_conv_layers(self) -> nn.ModuleList:
        """Create convolutional layers based on configuration."""
        conv_config = self.config['model']['conv_layers']
        layers = nn.ModuleList()
        
        in_channels = 1  # Start with 1 channel for mel-spectrogram
        
        for i, layer_config in enumerate(conv_config):
            out_channels = layer_config['filters']
            kernel_size = layer_config['kernel_size']
            activation = layer_config['activation']
            
            # 2D convolution for mel-spectrogram (frequency x time)
            conv_block = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True) if activation == 'relu' else nn.Identity(),
                nn.MaxPool2d(2, 2),
                nn.Dropout2d(self.dropout_rate * 0.5)
            )
            
            layers.append(conv_block)
            in_channels = out_channels
        
        return layers
    
    def _calculate_conv_output_size(self) -> int:
        """Calculate the output size after all convolution layers."""
        # Start with input dimensions
        h, w = self.input_features, self.sequence_length
        
        # Apply pooling reduction for each conv layer
        for _ in self.conv_layers:
            h = h // 2  # MaxPool2d with stride 2
            w = w // 2
        
        # Final number of channels
        final_channels = self.config['model']['conv_layers'][-1]['filters']
        
        return h * w * final_channels
    
    def _create_shared_layers(self) -> nn.Sequential:
        """Create shared dense layers."""
        dense_config = self.config['model']['dense_layers']
        layers = []
        
        # First layer takes flattened conv output
        in_features = self.conv_output_size
        
        for layer_config in dense_config:
            out_features = layer_config['units']
            activation = layer_config['activation']
            
            layers.extend([
                nn.Linear(in_features, out_features),
                nn.ReLU(inplace=True) if activation == 'relu' else nn.Identity(),
                nn.Dropout(self.dropout_rate)
            ])
            
            in_features = out_features
        
        return nn.Sequential(*layers)
    
    def _initialize_weights(self):
        """Initialize weights for the model."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Forward pass of the model.
        
        Args:
            x: Input mel-spectrogram tensor [batch_size, n_mels, time_steps]
            
        Returns:
            Dictionary containing gender and age predictions
        """
        # Add channel dimension for 2D convolution
        if x.dim() == 3:
            x = x.unsqueeze(1)  # [batch_size, 1, n_mels, time_steps]
        
        # Apply convolutional layers
        for conv_layer in self.conv_layers:
            x = conv_layer(x)
        
        # Flatten for dense layers
        x = torch.flatten(x, 1)
        
        # Apply shared dense layers
        shared_features = self.shared_layers(x)
        
        # Task-specific predictions
        gender_pred = self.gender_head(shared_features)
        age_pred = self.age_head(shared_features)
        
        return {
            'gender': gender_pred.squeeze(-1),
            'age': age_pred.squeeze(-1)
        }


class AudioLSTMModel(nn.Module):
    """
    LSTM-based model for audio gender and age prediction.
    Alternative architecture using recurrent layers.
    """
    
    def __init__(self, config: Dict[str, Any]):
        """Initialize the LSTM audio model."""
        super(AudioLSTMModel, self).__init__()
        
        self.config = config
        self.input_features = config['model']['input_features']
        self.hidden_size = 128
        self.num_layers = 2
        self.dropout_rate = config['model']['dropout_rate']
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=self.input_features,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=self.dropout_rate,
            bidirectional=True
        )
        
        # Dense layers
        lstm_output_size = self.hidden_size * 2  # Bidirectional
        self.shared_layers = nn.Sequential(
            nn.Linear(lstm_output_size, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout_rate),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(self.dropout_rate)
        )
        
        # Task-specific heads
        self.gender_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
        self.age_head = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 1)
        )
    
    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Forward pass for LSTM model."""
        # x shape: [batch_size, n_mels, time_steps]
        # Transpose for LSTM: [batch_size, time_steps, n_mels]
        x = x.transpose(1, 2)
        
        # LSTM forward pass
        lstm_out, (hidden, cell) = self.lstm(x)
        
        # Use the last output
        last_output = lstm_out[:, -1, :]
        
        # Shared processing
        shared_features = self.shared_layers(last_output)
        
        # Predictions
        gender_pred = self.gender_head(shared_features)
        age_pred = self.age_head(shared_features)
        
        return {
            'gender': gender_pred.squeeze(-1),
            'age': age_pred.squeeze(-1)
        }


class AudioModelFactory:
    """Factory class for creating audio models."""
    
    @staticmethod
    def create_model(config: Dict[str, Any]) -> nn.Module:
        """
        Create an audio model based on configuration.
        
        Args:
            config: Model configuration
            
        Returns:
            Initialized model
        """
        architecture = config['model']['architecture']
        
        if architecture == 'conv1d' or architecture == 'cnn':
            return AudioGenderAgeModel(config)
        elif architecture == 'lstm':
            return AudioLSTMModel(config)
        else:
            raise ValueError(f"Unsupported architecture: {architecture}")
    
    @staticmethod
    def load_pretrained(model_path: str, config: Dict[str, Any]) -> nn.Module:
        """
        Load a pre-trained audio model from checkpoint.
        
        Args:
            model_path: Path to the model checkpoint
            config: Model configuration
            
        Returns:
            Loaded model
        """
        model = AudioModelFactory.create_model(config)
        
        # Load state dict
        checkpoint = torch.load(model_path, map_location='cpu')
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        
        return model


# Example usage and testing
if __name__ == "__main__":
    # Example configuration
    config = {
        'model': {
            'architecture': 'conv1d',
            'input_features': 128,
            'sequence_length': 128,
            'dropout_rate': 0.3,
            'conv_layers': [
                {'filters': 64, 'kernel_size': 3, 'activation': 'relu'},
                {'filters': 128, 'kernel_size': 3, 'activation': 'relu'},
                {'filters': 256, 'kernel_size': 3, 'activation': 'relu'}
            ],
            'dense_layers': [
                {'units': 512, 'activation': 'relu'},
                {'units': 256, 'activation': 'relu'}
            ]
        }
    }
    
    # Create model
    model = AudioModelFactory.create_model(config)
    
    # Test forward pass
    batch_size = 4
    dummy_input = torch.randn(batch_size, 128, 128)  # [batch, n_mels, time_steps]
    
    with torch.no_grad():
        output = model(dummy_input)
        print(f"Gender predictions shape: {output['gender'].shape}")
        print(f"Age predictions shape: {output['age'].shape}")
    
    # Calculate model size
    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")
