"""
Training utilities and trainer class for gender prediction and age estimation models.
Handles training loop, validation, metrics tracking, and model checkpointing.
"""

import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from typing import Dict, Any, Optional, Tuple, List
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, r2_score
import yaml
from tqdm import tqdm


class MultiTaskLoss(nn.Module):
    """Multi-task loss function for gender and age prediction."""
    
    def __init__(self, loss_weights: Dict[str, float]):
        """
        Initialize multi-task loss.
        
        Args:
            loss_weights: Dictionary with weights for each task
        """
        super(MultiTaskLoss, self).__init__()
        self.loss_weights = loss_weights
        self.gender_loss = nn.BCELoss()
        self.age_loss = nn.L1Loss()  # Mean Absolute Error
    
    def forward(self, predictions: Dict[str, torch.Tensor], targets: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Calculate multi-task loss.
        
        Args:
            predictions: Model predictions
            targets: Ground truth targets
            
        Returns:
            Dictionary containing individual and total losses
        """
        gender_loss = self.gender_loss(predictions['gender'], targets['gender'])
        age_loss = self.age_loss(predictions['age'], targets['age'])
        
        total_loss = (
            self.loss_weights['gender'] * gender_loss +
            self.loss_weights['age'] * age_loss
        )
        
        return {
            'total_loss': total_loss,
            'gender_loss': gender_loss,
            'age_loss': age_loss
        }


class MetricsCalculator:
    """Calculate and track various metrics for model evaluation."""
    
    @staticmethod
    def calculate_gender_metrics(predictions: np.ndarray, targets: np.ndarray) -> Dict[str, float]:
        """Calculate gender classification metrics."""
        pred_binary = (predictions > 0.5).astype(int)
        target_binary = targets.astype(int)
        
        return {
            'accuracy': accuracy_score(target_binary, pred_binary),
            'precision': precision_score(target_binary, pred_binary, average='binary'),
            'recall': recall_score(target_binary, pred_binary, average='binary'),
            'f1': f1_score(target_binary, pred_binary, average='binary')
        }
    
    @staticmethod
    def calculate_age_metrics(predictions: np.ndarray, targets: np.ndarray) -> Dict[str, float]:
        """Calculate age regression metrics."""
        mae = np.mean(np.abs(predictions - targets))
        mse = np.mean((predictions - targets) ** 2)
        rmse = np.sqrt(mse)
        r2 = r2_score(targets, predictions)
        
        return {
            'mae': mae,
            'mse': mse,
            'rmse': rmse,
            'r2': r2
        }


class EarlyStopping:
    """Early stopping utility to prevent overfitting."""
    
    def __init__(self, patience: int = 10, min_delta: float = 0.001, mode: str = 'min'):
        """
        Initialize early stopping.
        
        Args:
            patience: Number of epochs to wait before stopping
            min_delta: Minimum change to qualify as improvement
            mode: 'min' for loss, 'max' for accuracy
        """
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
    
    def __call__(self, score: float) -> bool:
        """
        Check if training should be stopped.
        
        Args:
            score: Current validation score
            
        Returns:
            True if training should be stopped
        """
        if self.best_score is None:
            self.best_score = score
        elif self._is_improvement(score):
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        
        return self.early_stop
    
    def _is_improvement(self, score: float) -> bool:
        """Check if the score is an improvement."""
        if self.mode == 'min':
            return score < self.best_score - self.min_delta
        else:
            return score > self.best_score + self.min_delta


class ModelTrainer:
    """Main trainer class for gender and age prediction models."""
    
    def __init__(self, config: Dict[str, Any], model: nn.Module, device: torch.device):
        """
        Initialize the trainer.
        
        Args:
            config: Training configuration
            model: Model to train
            device: Device to use for training
        """
        self.config = config
        self.model = model.to(device)
        self.device = device
        
        # Training configuration
        self.epochs = config['training']['epochs']
        self.learning_rate = config['training']['learning_rate']
        
        # Initialize optimizer
        self.optimizer = self._create_optimizer()
        
        # Initialize scheduler
        self.scheduler = self._create_scheduler()
        
        # Initialize loss function
        self.criterion = MultiTaskLoss(config['training']['loss_weights'])
        
        # Initialize early stopping
        early_stop_config = config['training']['early_stopping']
        self.early_stopping = EarlyStopping(
            patience=early_stop_config['patience'],
            min_delta=early_stop_config['min_delta'],
            mode='min'
        )
        
        # Metrics calculator
        self.metrics_calc = MetricsCalculator()
        
        # Tensorboard writer
        self.writer = SummaryWriter(log_dir='logs/tensorboard')
        
        # Best model tracking
        self.best_val_loss = float('inf')
        self.save_path = config['checkpoint']['save_path']
        os.makedirs(self.save_path, exist_ok=True)
    
    def _create_optimizer(self) -> optim.Optimizer:
        """Create optimizer based on configuration."""
        optimizer_name = self.config['training']['optimizer'].lower()
        
        if optimizer_name == 'adam':
            return optim.Adam(self.model.parameters(), lr=self.learning_rate)
        elif optimizer_name == 'sgd':
            return optim.SGD(self.model.parameters(), lr=self.learning_rate, momentum=0.9)
        elif optimizer_name == 'adamw':
            return optim.AdamW(self.model.parameters(), lr=self.learning_rate)
        else:
            raise ValueError(f"Unsupported optimizer: {optimizer_name}")
    
    def _create_scheduler(self) -> Optional[optim.lr_scheduler._LRScheduler]:
        """Create learning rate scheduler based on configuration."""
        scheduler_name = self.config['training'].get('scheduler', 'none').lower()
        
        if scheduler_name == 'cosine':
            return optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=self.epochs)
        elif scheduler_name == 'step':
            step_size = self.config['training'].get('step_size', 30)
            gamma = self.config['training'].get('gamma', 0.1)
            return optim.lr_scheduler.StepLR(self.optimizer, step_size=step_size, gamma=gamma)
        elif scheduler_name == 'plateau':
            return optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, mode='min', patience=5)
        else:
            return None
    
    def train_epoch(self, train_loader: DataLoader) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        
        total_loss = 0.0
        gender_losses = []
        age_losses = []
        
        gender_preds = []
        gender_targets = []
        age_preds = []
        age_targets = []
        
        progress_bar = tqdm(train_loader, desc="Training")
        
        for batch in progress_bar:
            # Move data to device
            if 'image' in batch:
                inputs = batch['image'].to(self.device)
            else:
                inputs = batch['features'].to(self.device)
            
            gender_target = batch['gender'].to(self.device)
            age_target = batch['age'].to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            predictions = self.model(inputs)
            
            # Calculate loss
            targets = {'gender': gender_target, 'age': age_target}
            losses = self.criterion(predictions, targets)
            
            # Backward pass
            losses['total_loss'].backward()
            self.optimizer.step()
            
            # Track metrics
            total_loss += losses['total_loss'].item()
            gender_losses.append(losses['gender_loss'].item())
            age_losses.append(losses['age_loss'].item())
            
            # Store predictions for metrics calculation
            gender_preds.extend(predictions['gender'].detach().cpu().numpy())
            gender_targets.extend(gender_target.cpu().numpy())
            age_preds.extend(predictions['age'].detach().cpu().numpy())
            age_targets.extend(age_target.cpu().numpy())
            
            # Update progress bar
            progress_bar.set_postfix({
                'Loss': f"{losses['total_loss'].item():.4f}",
                'Gender': f"{losses['gender_loss'].item():.4f}",
                'Age': f"{losses['age_loss'].item():.4f}"
            })
        
        # Calculate epoch metrics
        gender_metrics = self.metrics_calc.calculate_gender_metrics(
            np.array(gender_preds), np.array(gender_targets)
        )
        age_metrics = self.metrics_calc.calculate_age_metrics(
            np.array(age_preds), np.array(age_targets)
        )
        
        return {
            'total_loss': total_loss / len(train_loader),
            'gender_loss': np.mean(gender_losses),
            'age_loss': np.mean(age_losses),
            'gender_accuracy': gender_metrics['accuracy'],
            'age_mae': age_metrics['mae']
        }
    
    def validate_epoch(self, val_loader: DataLoader) -> Dict[str, float]:
        """Validate for one epoch."""
        self.model.eval()
        
        total_loss = 0.0
        gender_losses = []
        age_losses = []
        
        gender_preds = []
        gender_targets = []
        age_preds = []
        age_targets = []
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validation"):
                # Move data to device
                if 'image' in batch:
                    inputs = batch['image'].to(self.device)
                else:
                    inputs = batch['features'].to(self.device)
                
                gender_target = batch['gender'].to(self.device)
                age_target = batch['age'].to(self.device)
                
                # Forward pass
                predictions = self.model(inputs)
                
                # Calculate loss
                targets = {'gender': gender_target, 'age': age_target}
                losses = self.criterion(predictions, targets)
                
                # Track metrics
                total_loss += losses['total_loss'].item()
                gender_losses.append(losses['gender_loss'].item())
                age_losses.append(losses['age_loss'].item())
                
                # Store predictions for metrics calculation
                gender_preds.extend(predictions['gender'].cpu().numpy())
                gender_targets.extend(gender_target.cpu().numpy())
                age_preds.extend(predictions['age'].cpu().numpy())
                age_targets.extend(age_target.cpu().numpy())
        
        # Calculate epoch metrics
        gender_metrics = self.metrics_calc.calculate_gender_metrics(
            np.array(gender_preds), np.array(gender_targets)
        )
        age_metrics = self.metrics_calc.calculate_age_metrics(
            np.array(age_preds), np.array(age_targets)
        )
        
        return {
            'total_loss': total_loss / len(val_loader),
            'gender_loss': np.mean(gender_losses),
            'age_loss': np.mean(age_losses),
            'gender_accuracy': gender_metrics['accuracy'],
            'gender_f1': gender_metrics['f1'],
            'age_mae': age_metrics['mae'],
            'age_r2': age_metrics['r2']
        }

    def save_checkpoint(self, epoch: int, val_loss: float, is_best: bool = False):
        """Save model checkpoint."""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'val_loss': val_loss,
            'config': self.config
        }

        # Save regular checkpoint
        checkpoint_path = os.path.join(self.save_path, f'checkpoint_epoch_{epoch}.pth')
        torch.save(checkpoint, checkpoint_path)

        # Save best model
        if is_best:
            best_path = os.path.join(self.save_path, 'best_model.pth')
            torch.save(checkpoint, best_path)
            print(f"New best model saved with validation loss: {val_loss:.4f}")

    def train(self, train_loader: DataLoader, val_loader: DataLoader) -> Dict[str, List[float]]:
        """
        Main training loop.

        Args:
            train_loader: Training data loader
            val_loader: Validation data loader

        Returns:
            Training history dictionary
        """
        print(f"Starting training for {self.epochs} epochs...")
        print(f"Device: {self.device}")
        print(f"Model parameters: {sum(p.numel() for p in self.model.parameters()):,}")

        history = {
            'train_loss': [],
            'val_loss': [],
            'train_gender_acc': [],
            'val_gender_acc': [],
            'train_age_mae': [],
            'val_age_mae': []
        }

        start_time = time.time()

        for epoch in range(self.epochs):
            epoch_start_time = time.time()

            print(f"\nEpoch {epoch + 1}/{self.epochs}")
            print("-" * 50)

            # Training phase
            train_metrics = self.train_epoch(train_loader)

            # Validation phase
            val_metrics = self.validate_epoch(val_loader)

            # Update learning rate scheduler
            if self.scheduler is not None:
                if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_metrics['total_loss'])
                else:
                    self.scheduler.step()

            # Log metrics
            current_lr = self.optimizer.param_groups[0]['lr']
            epoch_time = time.time() - epoch_start_time

            print(f"Train Loss: {train_metrics['total_loss']:.4f} | "
                  f"Val Loss: {val_metrics['total_loss']:.4f}")
            print(f"Train Gender Acc: {train_metrics['gender_accuracy']:.4f} | "
                  f"Val Gender Acc: {val_metrics['gender_accuracy']:.4f}")
            print(f"Train Age MAE: {train_metrics['age_mae']:.4f} | "
                  f"Val Age MAE: {val_metrics['age_mae']:.4f}")
            print(f"Learning Rate: {current_lr:.6f} | Time: {epoch_time:.2f}s")

            # Log to tensorboard
            self.writer.add_scalar('Loss/Train', train_metrics['total_loss'], epoch)
            self.writer.add_scalar('Loss/Validation', val_metrics['total_loss'], epoch)
            self.writer.add_scalar('Gender_Accuracy/Train', train_metrics['gender_accuracy'], epoch)
            self.writer.add_scalar('Gender_Accuracy/Validation', val_metrics['gender_accuracy'], epoch)
            self.writer.add_scalar('Age_MAE/Train', train_metrics['age_mae'], epoch)
            self.writer.add_scalar('Age_MAE/Validation', val_metrics['age_mae'], epoch)
            self.writer.add_scalar('Learning_Rate', current_lr, epoch)

            # Update history
            history['train_loss'].append(train_metrics['total_loss'])
            history['val_loss'].append(val_metrics['total_loss'])
            history['train_gender_acc'].append(train_metrics['gender_accuracy'])
            history['val_gender_acc'].append(val_metrics['gender_accuracy'])
            history['train_age_mae'].append(train_metrics['age_mae'])
            history['val_age_mae'].append(val_metrics['age_mae'])

            # Check for best model
            is_best = val_metrics['total_loss'] < self.best_val_loss
            if is_best:
                self.best_val_loss = val_metrics['total_loss']

            # Save checkpoint
            if self.config['checkpoint']['save_best_only']:
                if is_best:
                    self.save_checkpoint(epoch, val_metrics['total_loss'], is_best=True)
            else:
                self.save_checkpoint(epoch, val_metrics['total_loss'], is_best)

            # Early stopping check
            if self.early_stopping(val_metrics['total_loss']):
                print(f"\nEarly stopping triggered after {epoch + 1} epochs")
                break

        total_time = time.time() - start_time
        print(f"\nTraining completed in {total_time:.2f} seconds")
        print(f"Best validation loss: {self.best_val_loss:.4f}")

        self.writer.close()
        return history
