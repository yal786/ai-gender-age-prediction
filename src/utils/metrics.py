"""
Metrics utilities for model evaluation and performance tracking.
Includes classification and regression metrics for gender and age prediction.
"""

import numpy as np
import torch
from typing import Dict, List, Any, Optional, Tuple
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score,
    mean_absolute_error, mean_squared_error, r2_score
)
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


class GenderMetrics:
    """Metrics calculator for gender classification."""
    
    @staticmethod
    def calculate_metrics(predictions: np.ndarray, targets: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
        """
        Calculate comprehensive gender classification metrics.
        
        Args:
            predictions: Model predictions (probabilities)
            targets: True labels (0 or 1)
            threshold: Classification threshold
            
        Returns:
            Dictionary containing various metrics
        """
        # Convert predictions to binary
        pred_binary = (predictions >= threshold).astype(int)
        target_binary = targets.astype(int)
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(target_binary, pred_binary),
            'precision': precision_score(target_binary, pred_binary, average='binary', zero_division=0),
            'recall': recall_score(target_binary, pred_binary, average='binary', zero_division=0),
            'f1_score': f1_score(target_binary, pred_binary, average='binary', zero_division=0),
            'specificity': None,  # Will calculate below
            'sensitivity': recall_score(target_binary, pred_binary, average='binary', zero_division=0)
        }
        
        # Calculate confusion matrix
        cm = confusion_matrix(target_binary, pred_binary)
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
            metrics['true_positive_rate'] = tp / (tp + fn) if (tp + fn) > 0 else 0
            metrics['false_positive_rate'] = fp / (fp + tn) if (fp + tn) > 0 else 0
        
        # Calculate AUC if possible
        try:
            metrics['auc_roc'] = roc_auc_score(target_binary, predictions)
        except ValueError:
            metrics['auc_roc'] = 0.0
        
        return metrics
    
    @staticmethod
    def plot_confusion_matrix(predictions: np.ndarray, targets: np.ndarray, 
                            threshold: float = 0.5, save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot confusion matrix for gender classification.
        
        Args:
            predictions: Model predictions
            targets: True labels
            threshold: Classification threshold
            save_path: Path to save the plot
            
        Returns:
            Matplotlib figure
        """
        pred_binary = (predictions >= threshold).astype(int)
        target_binary = targets.astype(int)
        
        cm = confusion_matrix(target_binary, pred_binary)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Female', 'Male'], 
                   yticklabels=['Female', 'Male'], ax=ax)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        ax.set_title('Gender Classification Confusion Matrix')
        
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig


class AgeMetrics:
    """Metrics calculator for age regression."""
    
    @staticmethod
    def calculate_metrics(predictions: np.ndarray, targets: np.ndarray) -> Dict[str, float]:
        """
        Calculate comprehensive age regression metrics.
        
        Args:
            predictions: Model predictions
            targets: True age values
            
        Returns:
            Dictionary containing various metrics
        """
        # Basic regression metrics
        mae = mean_absolute_error(targets, predictions)
        mse = mean_squared_error(targets, predictions)
        rmse = np.sqrt(mse)
        r2 = r2_score(targets, predictions)
        
        # Additional age-specific metrics
        errors = np.abs(predictions - targets)
        
        metrics = {
            'mae': mae,
            'mse': mse,
            'rmse': rmse,
            'r2_score': r2,
            'mean_error': np.mean(predictions - targets),
            'std_error': np.std(predictions - targets),
            'median_absolute_error': np.median(errors),
            'max_error': np.max(errors),
            'min_error': np.min(errors),
            'accuracy_within_1_year': np.mean(errors <= 1.0),
            'accuracy_within_3_years': np.mean(errors <= 3.0),
            'accuracy_within_5_years': np.mean(errors <= 5.0),
            'accuracy_within_10_years': np.mean(errors <= 10.0)
        }
        
        return metrics
    
    @staticmethod
    def plot_predictions_vs_actual(predictions: np.ndarray, targets: np.ndarray, 
                                 save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot predictions vs actual age values.
        
        Args:
            predictions: Model predictions
            targets: True age values
            save_path: Path to save the plot
            
        Returns:
            Matplotlib figure
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Scatter plot
        ax1.scatter(targets, predictions, alpha=0.6)
        ax1.plot([targets.min(), targets.max()], [targets.min(), targets.max()], 'r--', lw=2)
        ax1.set_xlabel('Actual Age')
        ax1.set_ylabel('Predicted Age')
        ax1.set_title('Predicted vs Actual Age')
        ax1.grid(True, alpha=0.3)
        
        # Error distribution
        errors = predictions - targets
        ax2.hist(errors, bins=50, alpha=0.7, edgecolor='black')
        ax2.set_xlabel('Prediction Error (Predicted - Actual)')
        ax2.set_ylabel('Frequency')
        ax2.set_title('Age Prediction Error Distribution')
        ax2.axvline(x=0, color='red', linestyle='--', alpha=0.7)
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig


class ModelEvaluator:
    """Comprehensive model evaluator for gender and age prediction."""
    
    def __init__(self, model: torch.nn.Module, device: torch.device):
        """
        Initialize model evaluator.
        
        Args:
            model: Trained model
            device: Device for evaluation
        """
        self.model = model
        self.device = device
        self.model.eval()
    
    def evaluate_dataloader(self, dataloader, save_plots: bool = False, 
                          plot_dir: Optional[str] = None) -> Dict[str, Any]:
        """
        Evaluate model on a dataloader.
        
        Args:
            dataloader: PyTorch DataLoader
            save_plots: Whether to save evaluation plots
            plot_dir: Directory to save plots
            
        Returns:
            Dictionary containing evaluation results
        """
        all_gender_preds = []
        all_gender_targets = []
        all_age_preds = []
        all_age_targets = []
        
        self.model.eval()
        with torch.no_grad():
            for batch in dataloader:
                # Move data to device
                if 'image' in batch:
                    inputs = batch['image'].to(self.device)
                else:
                    inputs = batch['features'].to(self.device)
                
                gender_targets = batch['gender'].cpu().numpy()
                age_targets = batch['age'].cpu().numpy()
                
                # Get predictions
                predictions = self.model(inputs)
                gender_preds = predictions['gender'].cpu().numpy()
                age_preds = predictions['age'].cpu().numpy()
                
                # Store predictions
                all_gender_preds.extend(gender_preds)
                all_gender_targets.extend(gender_targets)
                all_age_preds.extend(age_preds)
                all_age_targets.extend(age_targets)
        
        # Convert to numpy arrays
        all_gender_preds = np.array(all_gender_preds)
        all_gender_targets = np.array(all_gender_targets)
        all_age_preds = np.array(all_age_preds)
        all_age_targets = np.array(all_age_targets)
        
        # Calculate metrics
        gender_metrics = GenderMetrics.calculate_metrics(all_gender_preds, all_gender_targets)
        age_metrics = AgeMetrics.calculate_metrics(all_age_preds, all_age_targets)
        
        results = {
            'gender_metrics': gender_metrics,
            'age_metrics': age_metrics,
            'predictions': {
                'gender': all_gender_preds,
                'age': all_age_preds
            },
            'targets': {
                'gender': all_gender_targets,
                'age': all_age_targets
            }
        }
        
        # Generate plots if requested
        if save_plots and plot_dir:
            Path(plot_dir).mkdir(parents=True, exist_ok=True)
            
            # Gender confusion matrix
            gender_fig = GenderMetrics.plot_confusion_matrix(
                all_gender_preds, all_gender_targets,
                save_path=f"{plot_dir}/gender_confusion_matrix.png"
            )
            plt.close(gender_fig)
            
            # Age prediction plots
            age_fig = AgeMetrics.plot_predictions_vs_actual(
                all_age_preds, all_age_targets,
                save_path=f"{plot_dir}/age_predictions.png"
            )
            plt.close(age_fig)
        
        return results
    
    def print_evaluation_report(self, results: Dict[str, Any]) -> None:
        """
        Print comprehensive evaluation report.
        
        Args:
            results: Evaluation results from evaluate_dataloader
        """
        print("=" * 60)
        print("MODEL EVALUATION REPORT")
        print("=" * 60)
        
        # Gender metrics
        print("\nGENDER CLASSIFICATION METRICS:")
        print("-" * 35)
        gender_metrics = results['gender_metrics']
        print(f"Accuracy:      {gender_metrics['accuracy']:.4f}")
        print(f"Precision:     {gender_metrics['precision']:.4f}")
        print(f"Recall:        {gender_metrics['recall']:.4f}")
        print(f"F1-Score:      {gender_metrics['f1_score']:.4f}")
        print(f"Specificity:   {gender_metrics['specificity']:.4f}")
        print(f"AUC-ROC:       {gender_metrics['auc_roc']:.4f}")
        
        # Age metrics
        print("\nAGE REGRESSION METRICS:")
        print("-" * 25)
        age_metrics = results['age_metrics']
        print(f"MAE:           {age_metrics['mae']:.2f} years")
        print(f"RMSE:          {age_metrics['rmse']:.2f} years")
        print(f"R² Score:      {age_metrics['r2_score']:.4f}")
        print(f"Median AE:     {age_metrics['median_absolute_error']:.2f} years")
        print(f"Within 1 year: {age_metrics['accuracy_within_1_year']:.1%}")
        print(f"Within 3 years: {age_metrics['accuracy_within_3_years']:.1%}")
        print(f"Within 5 years: {age_metrics['accuracy_within_5_years']:.1%}")
        
        print("=" * 60)


def calculate_model_complexity(model: torch.nn.Module) -> Dict[str, Any]:
    """
    Calculate model complexity metrics.
    
    Args:
        model: PyTorch model
        
    Returns:
        Dictionary containing complexity metrics
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    # Calculate model size in MB (assuming float32)
    model_size_mb = total_params * 4 / (1024 * 1024)
    
    return {
        'total_parameters': total_params,
        'trainable_parameters': trainable_params,
        'non_trainable_parameters': total_params - trainable_params,
        'model_size_mb': model_size_mb
    }