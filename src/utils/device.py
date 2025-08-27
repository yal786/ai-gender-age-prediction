"""
Device management utilities for PyTorch operations.
Handles GPU/CPU detection, memory management, and device optimization.
"""

import torch
import gc
from typing import Optional, Dict, Any
import psutil
import numpy as np


def get_device(device_preference: Optional[str] = None) -> torch.device:
    """
    Get the best available device for PyTorch operations.
    
    Args:
        device_preference: Preferred device ('cpu', 'cuda', 'mps', or 'auto')
        
    Returns:
        PyTorch device object
    """
    if device_preference is None or device_preference == 'auto':
        # Auto-detect best available device
        if torch.cuda.is_available():
            return torch.device('cuda')
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            return torch.device('mps')
        else:
            return torch.device('cpu')
    else:
        return torch.device(device_preference)


def get_device_info() -> Dict[str, Any]:
    """
    Get detailed information about available devices.
    
    Returns:
        Dictionary containing device information
    """
    info = {
        'cpu': {
            'available': True,
            'cores': psutil.cpu_count(),
            'memory_gb': psutil.virtual_memory().total / (1024**3)
        },
        'cuda': {
            'available': torch.cuda.is_available(),
            'device_count': 0,
            'devices': []
        },
        'mps': {
            'available': hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()
        }
    }
    
    # CUDA device information
    if torch.cuda.is_available():
        info['cuda']['device_count'] = torch.cuda.device_count()
        for i in range(torch.cuda.device_count()):
            device_props = torch.cuda.get_device_properties(i)
            info['cuda']['devices'].append({
                'id': i,
                'name': device_props.name,
                'memory_gb': device_props.total_memory / (1024**3),
                'compute_capability': f"{device_props.major}.{device_props.minor}"
            })
    
    return info


def print_device_info():
    """Print detailed device information."""
    info = get_device_info()
    
    print("=== Device Information ===")
    
    # CPU info
    print(f"CPU: {info['cpu']['cores']} cores, {info['cpu']['memory_gb']:.1f} GB RAM")
    
    # CUDA info
    if info['cuda']['available']:
        print(f"CUDA: Available ({info['cuda']['device_count']} devices)")
        for device in info['cuda']['devices']:
            print(f"  GPU {device['id']}: {device['name']} "
                  f"({device['memory_gb']:.1f} GB, CC {device['compute_capability']})")
    else:
        print("CUDA: Not available")
    
    # MPS info
    if info['mps']['available']:
        print("MPS (Apple Silicon): Available")
    else:
        print("MPS (Apple Silicon): Not available")
    
    print("=" * 27)


def clear_gpu_memory():
    """Clear GPU memory cache."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()


def get_gpu_memory_info(device_id: int = 0) -> Dict[str, float]:
    """
    Get GPU memory information.
    
    Args:
        device_id: GPU device ID
        
    Returns:
        Dictionary with memory information in GB
    """
    if not torch.cuda.is_available():
        return {'total': 0, 'allocated': 0, 'free': 0}
    
    total = torch.cuda.get_device_properties(device_id).total_memory / (1024**3)
    allocated = torch.cuda.memory_allocated(device_id) / (1024**3)
    free = total - allocated
    
    return {
        'total': total,
        'allocated': allocated,
        'free': free
    }


def check_gpu_memory(min_free_gb: float = 1.0, device_id: int = 0) -> bool:
    """
    Check if GPU has sufficient free memory.
    
    Args:
        min_free_gb: Minimum free memory required in GB
        device_id: GPU device ID
        
    Returns:
        True if sufficient memory is available
    """
    if not torch.cuda.is_available():
        return False
    
    memory_info = get_gpu_memory_info(device_id)
    return memory_info['free'] >= min_free_gb


def optimize_device_settings(device: torch.device) -> None:
    """
    Optimize device settings for training/inference.
    
    Args:
        device: PyTorch device
    """
    if device.type == 'cuda':
        # Enable cuDNN benchmark for consistent input sizes
        torch.backends.cudnn.benchmark = True
        # Optimize memory allocation
        torch.backends.cudnn.deterministic = False


def set_mixed_precision(enabled: bool = True) -> bool:
    """
    Configure mixed precision training.
    
    Args:
        enabled: Whether to enable mixed precision
        
    Returns:
        True if mixed precision is available and enabled
    """
    if enabled and torch.cuda.is_available():
        # Check if GPU supports mixed precision
        if torch.cuda.get_device_capability()[0] >= 7:  # Tensor cores available
            return True
    
    return False


def move_to_device(data, device: torch.device):
    """
    Recursively move data to the specified device.
    
    Args:
        data: Data to move (tensor, dict, list, or tuple)
        device: Target device
        
    Returns:
        Data moved to the specified device
    """
    if torch.is_tensor(data):
        return data.to(device, non_blocking=True)
    elif isinstance(data, dict):
        return {key: move_to_device(value, device) for key, value in data.items()}
    elif isinstance(data, list):
        return [move_to_device(item, device) for item in data]
    elif isinstance(data, tuple):
        return tuple(move_to_device(item, device) for item in data)
    else:
        return data


class DeviceManager:
    """Device manager for handling PyTorch device operations."""
    
    def __init__(self, device_preference: Optional[str] = None):
        """
        Initialize device manager.
        
        Args:
            device_preference: Preferred device type
        """
        self.device = get_device(device_preference)
        self.device_info = get_device_info()
        
        # Optimize device settings
        optimize_device_settings(self.device)
        
        print(f"Using device: {self.device}")
        if self.device.type == 'cuda':
            print(f"GPU: {self.device_info['cuda']['devices'][0]['name']}")
    
    def to_device(self, data):
        """Move data to the managed device."""
        return move_to_device(data, self.device)
    
    def clear_memory(self):
        """Clear device memory."""
        if self.device.type == 'cuda':
            clear_gpu_memory()
    
    def get_memory_info(self) -> Dict[str, float]:
        """Get current device memory information."""
        if self.device.type == 'cuda':
            return get_gpu_memory_info(self.device.index or 0)
        else:
            # For CPU, return system memory info
            memory = psutil.virtual_memory()
            return {
                'total': memory.total / (1024**3),
                'allocated': (memory.total - memory.available) / (1024**3),
                'free': memory.available / (1024**3)
            }
    
    def check_memory(self, min_free_gb: float = 1.0) -> bool:
        """Check if device has sufficient memory."""
        memory_info = self.get_memory_info()
        return memory_info['free'] >= min_free_gb


# Context manager for temporary device switching
class DeviceContext:
    """Context manager for temporary device switching."""
    
    def __init__(self, device: torch.device):
        """
        Initialize device context.
        
        Args:
            device: Target device
        """
        self.device = device
        self.previous_device = None
    
    def __enter__(self):
        """Enter device context."""
        if torch.cuda.is_available():
            self.previous_device = torch.cuda.current_device()
            if self.device.type == 'cuda':
                torch.cuda.set_device(self.device)
        return self.device
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Exit device context."""
        if self.previous_device is not None and torch.cuda.is_available():
            torch.cuda.set_device(self.previous_device)