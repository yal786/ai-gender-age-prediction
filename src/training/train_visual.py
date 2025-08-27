#!/usr/bin/env python3
"""
Training script for visual gender prediction and age estimation model.
Trains CNN-based models using transfer learning on facial image data.
"""

import os
import sys
import argparse
import time
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.models.visual.cnn_model import VisualModelFactory
from src.data.loaders.visual_loader import VisualDataLoader
from src.training.trainer import ModelTrainer
from src.utils.config import load_config, ConfigManager
from src.utils.device import DeviceManager, print_device_info
from src.utils.metrics import ModelEvaluator


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Train visual gender prediction and age estimation model"
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='configs/visual_config.yaml',
        help='Path to configuration file'
    )
    
    parser.add_argument(
        '--resume',
        type=str,
        default=None,
        help='Path to checkpoint to resume training from'
    )
    
    parser.add_argument(
        '--data-root',
        type=str,
        default='data',
        help='Root directory for data files'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default='outputs/visual',
        help='Output directory for models and logs'
    )
    
    parser.add_argument(
        '--device',
        type=str,
        default='auto',
        choices=['auto', 'cpu', 'cuda', 'mps'],
        help='Device to use for training'
    )
    
    parser.add_argument(
        '--batch-size',
        type=int,
        default=None,
        help='Override batch size from config'
    )
    
    parser.add_argument(
        '--epochs',
        type=int,
        default=None,
        help='Override number of epochs from config'
    )
    
    parser.add_argument(
        '--learning-rate',
        type=float,
        default=None,
        help='Override learning rate from config'
    )
    
    parser.add_argument(
        '--dry-run',
        action='store_true',
        help='Run a quick test without full training'
    )
    
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable verbose logging'
    )
    
    return parser.parse_args()


def setup_directories(output_dir: str):
    """Create necessary output directories."""
    directories = [
        output_dir,
        os.path.join(output_dir, 'models'),
        os.path.join(output_dir, 'logs'),
        os.path.join(output_dir, 'plots'),
        os.path.join(output_dir, 'checkpoints')
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)


def override_config(config: dict, args):
    """Override config with command line arguments."""
    if args.batch_size is not None:
        config['data']['batch_size'] = args.batch_size
    
    if args.epochs is not None:
        config['training']['epochs'] = args.epochs
    
    if args.learning_rate is not None:
        config['training']['learning_rate'] = args.learning_rate
    
    if args.device != 'auto':
        config['device'] = args.device
    
    return config


def create_data_loaders(config: dict, data_root: str) -> tuple:
    """
    Create data loaders for training, validation, and testing.
    
    Args:
        config: Configuration dictionary
        data_root: Root directory for data
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    # Initialize data loader
    data_loader_manager = VisualDataLoader(config)
    
    # Create data loaders
    train_loader = data_loader_manager.create_dataloader(
        data_path=os.path.join(data_root, 'visual/train/images'),
        csv_file=os.path.join(data_root, 'visual/train/labels.csv'),
        mode='train'
    )
    
    val_loader = data_loader_manager.create_dataloader(
        data_path=os.path.join(data_root, 'visual/val/images'),
        csv_file=os.path.join(data_root, 'visual/val/labels.csv'),
        mode='val'
    )
    
    test_loader = data_loader_manager.create_dataloader(
        data_path=os.path.join(data_root, 'visual/test/images'),
        csv_file=os.path.join(data_root, 'visual/test/labels.csv'),
        mode='test'
    )
    
    return train_loader, val_loader, test_loader


def main():
    """Main training function."""
    # Parse arguments
    args = parse_arguments()
    
    print("=" * 60)
    print("VISUAL MODEL TRAINING")
    print("=" * 60)
    print(f"Config file: {args.config}")
    print(f"Data root: {args.data_root}")
    print(f"Output directory: {args.output_dir}")
    print(f"Device preference: {args.device}")
    
    # Setup directories
    setup_directories(args.output_dir)
    
    # Load configuration
    try:
        config = load_config(args.config)
        config = override_config(config, args)
        
        # Save used configuration
        config_manager = ConfigManager()
        config_manager.config = config
        config_manager.save(os.path.join(args.output_dir, 'config_used.yaml'))
        
    except Exception as e:
        print(f"Error loading configuration: {e}")
        return 1
    
    # Setup device
    device_manager = DeviceManager(args.device)
    device = device_manager.device
    
    if args.verbose:
        print_device_info()
    
    print(f"\nUsing device: {device}")
    
    # Create model
    try:
        print("\nCreating model...")
        model = VisualModelFactory.create_model(config)
        model = model.to(device)
        
        # Print model info
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Model: {config['model']['architecture']}")
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        
    except Exception as e:
        print(f"Error creating model: {e}")
        return 1
    
    # Load checkpoint if resuming
    start_epoch = 0
    if args.resume:
        try:
            print(f"\nLoading checkpoint: {args.resume}")
            checkpoint = torch.load(args.resume, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            start_epoch = checkpoint.get('epoch', 0) + 1
            print(f"Resumed from epoch {start_epoch}")
        except Exception as e:
            print(f"Error loading checkpoint: {e}")
            return 1
    
    # Create data loaders
    try:
        print("\nCreating data loaders...")
        train_loader, val_loader, test_loader = create_data_loaders(config, args.data_root)
        
        print(f"Training samples: {len(train_loader.dataset):,}")
        print(f"Validation samples: {len(val_loader.dataset):,}")
        print(f"Test samples: {len(test_loader.dataset):,}")
        
    except Exception as e:
        print(f"Error creating data loaders: {e}")
        print("\nPlease ensure your data is organized as follows:")
        print("data/")
        print("├── visual/")
        print("│   ├── train/")
        print("│   │   ├── images/")
        print("│   │   └── labels.csv")
        print("│   ├── val/")
        print("│   │   ├── images/")
        print("│   │   └── labels.csv")
        print("│   └── test/")
        print("│       ├── images/")
        print("│       └── labels.csv")
        return 1
    
    # Dry run check
    if args.dry_run:
        print("\nPerforming dry run...")
        try:
            model.train()
            sample_batch = next(iter(train_loader))
            inputs = sample_batch['image'].to(device)
            outputs = model(inputs)
            print(f"Dry run successful!")
            print(f"Input shape: {inputs.shape}")
            print(f"Gender output shape: {outputs['gender'].shape}")
            print(f"Age output shape: {outputs['age'].shape}")
            return 0
        except Exception as e:
            print(f"Dry run failed: {e}")
            return 1
    
    # Update checkpoint save path
    config['checkpoint']['save_path'] = os.path.join(args.output_dir, 'checkpoints')
    
    # Initialize trainer
    try:
        print("\nInitializing trainer...")
        trainer = ModelTrainer(config, model, device)
        
    except Exception as e:
        print(f"Error initializing trainer: {e}")
        return 1
    
    # Start training
    try:
        print("\nStarting training...")
        start_time = time.time()
        
        history = trainer.train(train_loader, val_loader)
        
        training_time = time.time() - start_time
        print(f"\nTraining completed in {training_time:.2f} seconds")
        
        # Save training history
        import json
        with open(os.path.join(args.output_dir, 'training_history.json'), 'w') as f:
            json.dump(history, f, indent=2)
        
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
        return 1
    except Exception as e:
        print(f"Error during training: {e}")
        return 1
    
    # Evaluate on test set
    try:
        print("\nEvaluating on test set...")
        evaluator = ModelEvaluator(model, device)
        test_results = evaluator.evaluate_dataloader(
            test_loader,
            save_plots=True,
            plot_dir=os.path.join(args.output_dir, 'plots')
        )
        
        evaluator.print_evaluation_report(test_results)
        
        # Save test results
        import json
        # Convert numpy arrays to lists for JSON serialization
        test_results_json = {
            'gender_metrics': test_results['gender_metrics'],
            'age_metrics': test_results['age_metrics']
        }
        
        with open(os.path.join(args.output_dir, 'test_results.json'), 'w') as f:
            json.dump(test_results_json, f, indent=2)
        
    except Exception as e:
        print(f"Error during evaluation: {e}")
        print("Training completed but evaluation failed")
    
    print(f"\nAll outputs saved to: {args.output_dir}")
    print("Training completed successfully!")
    
    return 0


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)