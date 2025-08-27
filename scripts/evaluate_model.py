#!/usr/bin/env python3
"""
Model evaluation script for gender prediction and age estimation models.
Provides comprehensive analysis of model performance with detailed metrics and visualizations.
"""

import os
import sys
import argparse
import json
from pathlib import Path
from typing import Dict, Any, Optional

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

from src.models.visual.cnn_model import VisualModelFactory
from src.models.audio.cnn_model import AudioModelFactory
from src.data.loaders.visual_loader import VisualDataLoader
from src.data.loaders.audio_loader import AudioDataLoader
from src.utils.config import load_config
from src.utils.device import DeviceManager
from src.utils.metrics import ModelEvaluator, GenderMetrics, AgeMetrics, calculate_model_complexity


class ComprehensiveModelEvaluator:
    """Comprehensive model evaluator with detailed analysis."""
    
    def __init__(self, model_type: str, model_path: str, config_path: str, device: str = 'auto'):
        """
        Initialize comprehensive evaluator.
        
        Args:
            model_type: 'visual' or 'audio'
            model_path: Path to trained model
            config_path: Path to configuration file
            device: Device to use
        """
        self.model_type = model_type
        self.model_path = model_path
        self.config_path = config_path
        
        # Setup device
        self.device_manager = DeviceManager(device)
        self.device = self.device_manager.device
        
        # Load configuration
        self.config = load_config(config_path)
        
        # Load model
        self.model = self._load_model()
        self.model.eval()
        
        # Initialize evaluator
        self.evaluator = ModelEvaluator(self.model, self.device)
        
        print(f"Loaded {model_type} model for evaluation")
    
    def _load_model(self) -> torch.nn.Module:
        """Load the trained model."""
        if self.model_type == 'visual':
            model = VisualModelFactory.load_pretrained(self.model_path, self.config)
        elif self.model_type == 'audio':
            model = AudioModelFactory.load_pretrained(self.model_path, self.config)
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")
        
        return model.to(self.device)
    
    def create_dataloader(self, data_path: str, csv_file: str):
        """Create dataloader for evaluation."""
        if self.model_type == 'visual':
            loader_manager = VisualDataLoader(self.config)
            return loader_manager.create_dataloader(data_path, csv_file, mode='test')
        elif self.model_type == 'audio':
            loader_manager = AudioDataLoader(self.config)
            return loader_manager.create_dataloader(data_path, csv_file, mode='test')
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")
    
    def evaluate_comprehensive(self, dataloader, output_dir: str) -> Dict[str, Any]:
        """
        Perform comprehensive evaluation.
        
        Args:
            dataloader: DataLoader for evaluation
            output_dir: Directory to save results
            
        Returns:
            Comprehensive evaluation results
        """
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Basic evaluation
        print("Performing basic evaluation...")
        results = self.evaluator.evaluate_dataloader(
            dataloader,
            save_plots=True,
            plot_dir=os.path.join(output_dir, 'plots')
        )
        
        # Model complexity analysis
        print("Analyzing model complexity...")
        complexity = calculate_model_complexity(self.model)
        results['model_complexity'] = complexity
        
        # Detailed analysis
        print("Performing detailed analysis...")
        detailed_results = self._detailed_analysis(results, output_dir)
        results.update(detailed_results)
        
        # Generate comprehensive report
        print("Generating comprehensive report...")
        self._generate_comprehensive_report(results, output_dir)
        
        return results
    
    def _detailed_analysis(self, results: Dict[str, Any], output_dir: str) -> Dict[str, Any]:
        """Perform detailed analysis of results."""
        detailed = {}
        
        # Age groups analysis
        age_preds = results['predictions']['age']
        age_targets = results['targets']['age']
        
        age_group_analysis = self._analyze_age_groups(age_preds, age_targets)
        detailed['age_group_analysis'] = age_group_analysis
        
        # Gender confidence analysis
        gender_preds = results['predictions']['gender']
        gender_targets = results['targets']['gender']
        
        confidence_analysis = self._analyze_confidence(gender_preds, gender_targets)
        detailed['confidence_analysis'] = confidence_analysis
        
        # Error analysis
        error_analysis = self._analyze_errors(age_preds, age_targets, gender_preds, gender_targets)
        detailed['error_analysis'] = error_analysis
        
        # Performance by demographics
        demographic_analysis = self._analyze_by_demographics(
            age_preds, age_targets, gender_preds, gender_targets
        )
        detailed['demographic_analysis'] = demographic_analysis
        
        return detailed
    
    def _analyze_age_groups(self, age_preds: np.ndarray, age_targets: np.ndarray) -> Dict[str, Any]:
        """Analyze performance by age groups."""
        # Define age groups
        age_groups = {
            'Young (18-30)': (18, 30),
            'Middle (31-50)': (31, 50),
            'Senior (51-70)': (51, 70),
            'Elderly (71+)': (71, 100)
        }
        
        analysis = {}
        
        for group_name, (min_age, max_age) in age_groups.items():
            # Find samples in this age group
            mask = (age_targets >= min_age) & (age_targets <= max_age)
            
            if np.sum(mask) > 0:
                group_preds = age_preds[mask]
                group_targets = age_targets[mask]
                
                metrics = AgeMetrics.calculate_metrics(group_preds, group_targets)
                analysis[group_name] = {
                    'count': int(np.sum(mask)),
                    'metrics': metrics
                }
        
        return analysis
    
    def _analyze_confidence(self, gender_preds: np.ndarray, gender_targets: np.ndarray) -> Dict[str, Any]:
        """Analyze gender prediction confidence."""
        # Calculate confidence (distance from 0.5)
        confidence = np.abs(gender_preds - 0.5) * 2
        
        # Bin by confidence levels
        confidence_bins = {
            'Low (0.0-0.6)': (0.0, 0.6),
            'Medium (0.6-0.8)': (0.6, 0.8),
            'High (0.8-1.0)': (0.8, 1.0)
        }
        
        analysis = {}
        
        for bin_name, (min_conf, max_conf) in confidence_bins.items():
            mask = (confidence >= min_conf) & (confidence < max_conf)
            
            if np.sum(mask) > 0:
                bin_preds = gender_preds[mask]
                bin_targets = gender_targets[mask]
                
                metrics = GenderMetrics.calculate_metrics(bin_preds, bin_targets)
                analysis[bin_name] = {
                    'count': int(np.sum(mask)),
                    'metrics': metrics,
                    'avg_confidence': float(np.mean(confidence[mask]))
                }
        
        return analysis
    
    def _analyze_errors(self, age_preds: np.ndarray, age_targets: np.ndarray, 
                       gender_preds: np.ndarray, gender_targets: np.ndarray) -> Dict[str, Any]:
        """Analyze prediction errors."""
        age_errors = np.abs(age_preds - age_targets)
        gender_errors = np.abs((gender_preds > 0.5).astype(int) - gender_targets.astype(int))
        
        return {
            'age_error_distribution': {
                'percentile_25': float(np.percentile(age_errors, 25)),
                'percentile_50': float(np.percentile(age_errors, 50)),
                'percentile_75': float(np.percentile(age_errors, 75)),
                'percentile_90': float(np.percentile(age_errors, 90)),
                'percentile_95': float(np.percentile(age_errors, 95))
            },
            'gender_error_rate': float(np.mean(gender_errors)),
            'large_age_errors': {
                'count_above_10_years': int(np.sum(age_errors > 10)),
                'count_above_15_years': int(np.sum(age_errors > 15)),
                'percentage_above_10_years': float(np.mean(age_errors > 10) * 100)
            }
        }
    
    def _analyze_by_demographics(self, age_preds: np.ndarray, age_targets: np.ndarray,
                               gender_preds: np.ndarray, gender_targets: np.ndarray) -> Dict[str, Any]:
        """Analyze performance by demographic groups."""
        analysis = {}
        
        # Performance by gender
        for gender_label, gender_value in [('Female', 0), ('Male', 1)]:
            mask = gender_targets == gender_value
            
            if np.sum(mask) > 0:
                # Age performance for this gender
                group_age_preds = age_preds[mask]
                group_age_targets = age_targets[mask]
                age_metrics = AgeMetrics.calculate_metrics(group_age_preds, group_age_targets)
                
                # Gender prediction accuracy for this group
                group_gender_preds = gender_preds[mask]
                group_gender_targets = gender_targets[mask]
                gender_metrics = GenderMetrics.calculate_metrics(group_gender_preds, group_gender_targets)
                
                analysis[f'{gender_label}_samples'] = {
                    'count': int(np.sum(mask)),
                    'age_performance': age_metrics,
                    'gender_accuracy': gender_metrics['accuracy']
                }
        
        return analysis
    
    def _generate_comprehensive_report(self, results: Dict[str, Any], output_dir: str):
        """Generate comprehensive evaluation report."""
        report_path = os.path.join(output_dir, 'comprehensive_report.txt')
        
        with open(report_path, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write("COMPREHENSIVE MODEL EVALUATION REPORT\n")
            f.write("=" * 80 + "\n")
            f.write(f"Model Type: {self.model_type.upper()}\n")
            f.write(f"Model Path: {self.model_path}\n")
            f.write(f"Config Path: {self.config_path}\n")
            f.write("\n")
            
            # Model complexity
            complexity = results['model_complexity']
            f.write("MODEL COMPLEXITY\n")
            f.write("-" * 20 + "\n")
            f.write(f"Total Parameters: {complexity['total_parameters']:,}\n")
            f.write(f"Trainable Parameters: {complexity['trainable_parameters']:,}\n")
            f.write(f"Model Size: {complexity['model_size_mb']:.2f} MB\n")
            f.write("\n")
            
            # Overall performance
            f.write("OVERALL PERFORMANCE\n")
            f.write("-" * 20 + "\n")
            
            gender_metrics = results['gender_metrics']
            f.write(f"Gender Classification:\n")
            f.write(f"  Accuracy: {gender_metrics['accuracy']:.4f}\n")
            f.write(f"  Precision: {gender_metrics['precision']:.4f}\n")
            f.write(f"  Recall: {gender_metrics['recall']:.4f}\n")
            f.write(f"  F1-Score: {gender_metrics['f1_score']:.4f}\n")
            
            age_metrics = results['age_metrics']
            f.write(f"\nAge Estimation:\n")
            f.write(f"  MAE: {age_metrics['mae']:.2f} years\n")
            f.write(f"  RMSE: {age_metrics['rmse']:.2f} years\n")
            f.write(f"  R² Score: {age_metrics['r2_score']:.4f}\n")
            f.write(f"  Within 1 year: {age_metrics['accuracy_within_1_year']:.1%}\n")
            f.write(f"  Within 3 years: {age_metrics['accuracy_within_3_years']:.1%}\n")
            f.write(f"  Within 5 years: {age_metrics['accuracy_within_5_years']:.1%}\n")
            f.write("\n")
            
            # Age group analysis
            if 'age_group_analysis' in results:
                f.write("PERFORMANCE BY AGE GROUP\n")
                f.write("-" * 30 + "\n")
                for group, data in results['age_group_analysis'].items():
                    f.write(f"{group} (n={data['count']}):\n")
                    f.write(f"  MAE: {data['metrics']['mae']:.2f} years\n")
                    f.write(f"  Within 3 years: {data['metrics']['accuracy_within_3_years']:.1%}\n")
                f.write("\n")
            
            # Confidence analysis
            if 'confidence_analysis' in results:
                f.write("GENDER PREDICTION BY CONFIDENCE LEVEL\n")
                f.write("-" * 40 + "\n")
                for level, data in results['confidence_analysis'].items():
                    f.write(f"{level} (n={data['count']}):\n")
                    f.write(f"  Accuracy: {data['metrics']['accuracy']:.4f}\n")
                    f.write(f"  Avg Confidence: {data['avg_confidence']:.3f}\n")
                f.write("\n")
            
            # Demographic analysis
            if 'demographic_analysis' in results:
                f.write("PERFORMANCE BY DEMOGRAPHICS\n")
                f.write("-" * 30 + "\n")
                for group, data in results['demographic_analysis'].items():
                    if 'samples' in group:
                        f.write(f"{group.replace('_samples', '').title()} (n={data['count']}):\n")
                        f.write(f"  Age MAE: {data['age_performance']['mae']:.2f} years\n")
                        f.write(f"  Gender Accuracy: {data['gender_accuracy']:.4f}\n")
                f.write("\n")
            
            # Error analysis
            if 'error_analysis' in results:
                error_dist = results['error_analysis']['age_error_distribution']
                f.write("ERROR ANALYSIS\n")
                f.write("-" * 15 + "\n")
                f.write("Age Error Distribution (percentiles):\n")
                f.write(f"  25th: {error_dist['percentile_25']:.2f} years\n")
                f.write(f"  50th: {error_dist['percentile_50']:.2f} years\n")
                f.write(f"  75th: {error_dist['percentile_75']:.2f} years\n")
                f.write(f"  90th: {error_dist['percentile_90']:.2f} years\n")
                f.write(f"  95th: {error_dist['percentile_95']:.2f} years\n")
                
                large_errors = results['error_analysis']['large_age_errors']
                f.write(f"\nLarge Errors (>10 years): {large_errors['count_above_10_years']} ")
                f.write(f"({large_errors['percentage_above_10_years']:.1f}%)\n")
        
        # Save JSON results
        json_path = os.path.join(output_dir, 'evaluation_results.json')
        
        # Convert numpy arrays to lists for JSON serialization
        json_results = {}
        for key, value in results.items():
            if key in ['predictions', 'targets']:
                continue  # Skip large arrays
            json_results[key] = value
        
        with open(json_path, 'w') as f:
            json.dump(json_results, f, indent=2, default=str)
        
        print(f"Comprehensive report saved to: {report_path}")
        print(f"JSON results saved to: {json_path}")


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Comprehensive model evaluation")
    
    parser.add_argument(
        '--model-type',
        type=str,
        required=True,
        choices=['visual', 'audio'],
        help='Model type to evaluate'
    )
    
    parser.add_argument(
        '--model-path',
        type=str,
        required=True,
        help='Path to trained model checkpoint'
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default=None,
        help='Path to model configuration file'
    )
    
    parser.add_argument(
        '--data-path',
        type=str,
        required=True,
        help='Path to test data directory'
    )
    
    parser.add_argument(
        '--csv-file',
        type=str,
        required=True,
        help='Path to test CSV file'
    )
    
    parser.add_argument(
        '--output-dir',
        type=str,
        default='evaluation_results',
        help='Output directory for results'
    )
    
    parser.add_argument(
        '--device',
        type=str,
        default='auto',
        choices=['auto', 'cpu', 'cuda', 'mps'],
        help='Device to use for evaluation'
    )
    
    return parser.parse_args()


def main():
    """Main evaluation function."""
    args = parse_arguments()
    
    # Determine config path
    if args.config is None:
        args.config = f'configs/{args.model_type}_config.yaml'
    
    print("=" * 60)
    print("COMPREHENSIVE MODEL EVALUATION")
    print("=" * 60)
    print(f"Model type: {args.model_type}")
    print(f"Model path: {args.model_path}")
    print(f"Config path: {args.config}")
    print(f"Data path: {args.data_path}")
    print(f"CSV file: {args.csv_file}")
    print(f"Output directory: {args.output_dir}")
    
    # Check if files exist
    for path, name in [(args.model_path, "Model"), (args.config, "Config"), 
                       (args.data_path, "Data directory"), (args.csv_file, "CSV file")]:
        if not os.path.exists(path):
            print(f"Error: {name} not found: {path}")
            return 1
    
    try:
        # Initialize evaluator
        evaluator = ComprehensiveModelEvaluator(
            args.model_type, args.model_path, args.config, args.device
        )
        
        # Create dataloader
        dataloader = evaluator.create_dataloader(args.data_path, args.csv_file)
        print(f"Loaded {len(dataloader.dataset)} test samples")
        
        # Perform evaluation
        results = evaluator.evaluate_comprehensive(dataloader, args.output_dir)
        
        # Print summary
        evaluator.evaluator.print_evaluation_report(results)
        
        print(f"\nComprehensive evaluation completed!")
        print(f"Results saved to: {args.output_dir}")
        
        return 0
        
    except Exception as e:
        print(f"Error during evaluation: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)