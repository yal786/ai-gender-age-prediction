"""
Configuration utilities for loading and managing YAML configuration files.
"""

import yaml
import os
from typing import Dict, Any, Optional
import torch


def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load configuration from YAML file.
    
    Args:
        config_path: Path to the YAML configuration file
        
    Returns:
        Configuration dictionary
        
    Raises:
        FileNotFoundError: If config file doesn't exist
        yaml.YAMLError: If config file is invalid
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    with open(config_path, 'r', encoding='utf-8') as file:
        config = yaml.safe_load(file)
    
    return config


def save_config(config: Dict[str, Any], config_path: str) -> None:
    """
    Save configuration to YAML file.
    
    Args:
        config: Configuration dictionary
        config_path: Path to save the configuration file
    """
    os.makedirs(os.path.dirname(config_path), exist_ok=True)
    
    with open(config_path, 'w', encoding='utf-8') as file:
        yaml.dump(config, file, default_flow_style=False, indent=2)


def merge_configs(base_config: Dict[str, Any], override_config: Dict[str, Any]) -> Dict[str, Any]:
    """
    Merge two configuration dictionaries.
    
    Args:
        base_config: Base configuration dictionary
        override_config: Override configuration dictionary
        
    Returns:
        Merged configuration dictionary
    """
    merged = base_config.copy()
    
    for key, value in override_config.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = merge_configs(merged[key], value)
        else:
            merged[key] = value
    
    return merged


def validate_config(config: Dict[str, Any], required_keys: list) -> bool:
    """
    Validate that all required keys exist in the configuration.
    
    Args:
        config: Configuration dictionary
        required_keys: List of required keys (can use dot notation for nested keys)
        
    Returns:
        True if all required keys exist
        
    Raises:
        KeyError: If a required key is missing
    """
    for key in required_keys:
        if '.' in key:
            # Handle nested keys
            keys = key.split('.')
            current = config
            for k in keys:
                if k not in current:
                    raise KeyError(f"Required configuration key missing: {key}")
                current = current[k]
        else:
            if key not in config:
                raise KeyError(f"Required configuration key missing: {key}")
    
    return True


def get_device_from_config(config: Dict[str, Any]) -> torch.device:
    """
    Get PyTorch device from configuration.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        PyTorch device
    """
    device_str = config.get('device', 'auto')
    
    if device_str == 'auto':
        if torch.cuda.is_available():
            device = torch.device('cuda')
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            device = torch.device('mps')
        else:
            device = torch.device('cpu')
    else:
        device = torch.device(device_str)
    
    return device


def update_config_paths(config: Dict[str, Any], base_path: str) -> Dict[str, Any]:
    """
    Update relative paths in configuration to be relative to base_path.
    
    Args:
        config: Configuration dictionary
        base_path: Base path for relative paths
        
    Returns:
        Updated configuration dictionary
    """
    updated_config = config.copy()
    
    # Update data paths
    if 'data' in updated_config:
        data_config = updated_config['data']
        for key in ['train_path', 'val_path', 'test_path']:
            if key in data_config and not os.path.isabs(data_config[key]):
                data_config[key] = os.path.join(base_path, data_config[key])
    
    # Update checkpoint save path
    if 'checkpoint' in updated_config and 'save_path' in updated_config['checkpoint']:
        save_path = updated_config['checkpoint']['save_path']
        if not os.path.isabs(save_path):
            updated_config['checkpoint']['save_path'] = os.path.join(base_path, save_path)
    
    return updated_config


class ConfigManager:
    """Manager class for handling configuration files."""
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize configuration manager.
        
        Args:
            config_path: Path to configuration file
        """
        self.config_path = config_path
        self.config = None
        
        if config_path:
            self.load(config_path)
    
    def load(self, config_path: str) -> None:
        """Load configuration from file."""
        self.config_path = config_path
        self.config = load_config(config_path)
    
    def save(self, config_path: Optional[str] = None) -> None:
        """Save configuration to file."""
        save_path = config_path or self.config_path
        if save_path is None:
            raise ValueError("No config path specified")
        
        save_config(self.config, save_path)
    
    def get(self, key: str, default: Any = None) -> Any:
        """Get configuration value by key (supports dot notation)."""
        if self.config is None:
            return default
        
        if '.' in key:
            keys = key.split('.')
            current = self.config
            for k in keys:
                if isinstance(current, dict) and k in current:
                    current = current[k]
                else:
                    return default
            return current
        else:
            return self.config.get(key, default)
    
    def set(self, key: str, value: Any) -> None:
        """Set configuration value by key (supports dot notation)."""
        if self.config is None:
            self.config = {}
        
        if '.' in key:
            keys = key.split('.')
            current = self.config
            for k in keys[:-1]:
                if k not in current:
                    current[k] = {}
                current = current[k]
            current[keys[-1]] = value
        else:
            self.config[key] = value
    
    def update(self, updates: Dict[str, Any]) -> None:
        """Update configuration with new values."""
        if self.config is None:
            self.config = {}
        
        self.config = merge_configs(self.config, updates)