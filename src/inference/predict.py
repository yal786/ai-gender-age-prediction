#!/usr/bin/env python3
"""
Inference script for gender prediction and age estimation.
Supports both visual (image/video) and audio (voice) inputs.
"""

import os
import sys
import argparse
import time
from pathlib import Path
from typing import Dict, Any, Optional, Union

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.append(str(project_root))

import torch
import numpy as np
from PIL import Image
import cv2

from src.models.visual.cnn_model import VisualModelFactory
from src.models.audio.cnn_model import AudioModelFactory
from src.data.loaders.visual_loader import preprocess_image, detect_faces
from src.data.loaders.audio_loader import preprocess_audio
from src.utils.config import load_config
from src.utils.device import DeviceManager


class InferenceEngine:
    """Unified inference engine for gender and age prediction."""
    
    def __init__(self, model_type: str, model_path: str, config_path: str, device: str = 'auto'):
        """
        Initialize inference engine.
        
        Args:
            model_type: 'visual' or 'audio'
            model_path: Path to trained model checkpoint
            config_path: Path to model configuration
            device: Device to use for inference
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
        
        print(f"Loaded {model_type} model on {self.device}")
    
    def _load_model(self) -> torch.nn.Module:
        """Load the trained model."""
        if self.model_type == 'visual':
            model = VisualModelFactory.load_pretrained(self.model_path, self.config)
        elif self.model_type == 'audio':
            model = AudioModelFactory.load_pretrained(self.model_path, self.config)
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")
        
        return model.to(self.device)
    
    def predict(self, input_path: str) -> Dict[str, Any]:
        """
        Make prediction on input file.
        
        Args:
            input_path: Path to input file (image or audio)
            
        Returns:
            Dictionary containing predictions and metadata
        """
        start_time = time.time()
        
        if self.model_type == 'visual':
            result = self._predict_visual(input_path)
        elif self.model_type == 'audio':
            result = self._predict_audio(input_path)
        else:
            raise ValueError(f"Unsupported model type: {self.model_type}")
        
        # Add timing and metadata
        result['inference_time'] = time.time() - start_time
        result['model_type'] = self.model_type
        result['input_file'] = input_path
        
        return result
    
    def _predict_visual(self, image_path: str) -> Dict[str, Any]:
        """Make prediction on image."""
        # Check if file exists
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file not found: {image_path}")
        
        # Detect faces (optional)
        faces = detect_faces(image_path)
        
        # Preprocess image
        image_size = tuple(self.config['data']['image_size'])
        image_tensor = preprocess_image(image_path, image_size)
        image_tensor = image_tensor.to(self.device)
        
        # Make prediction
        with torch.no_grad():
            predictions = self.model(image_tensor)
        
        # Process results
        gender_prob = float(predictions['gender'].cpu().numpy()[0])
        age_pred = float(predictions['age'].cpu().numpy()[0])
        
        # Convert gender probability to label
        gender_label = 'Male' if gender_prob > 0.5 else 'Female'
        gender_confidence = gender_prob if gender_prob > 0.5 else (1.0 - gender_prob)
        
        return {
            'gender': {
                'label': gender_label,
                'probability': gender_prob,
                'confidence': gender_confidence
            },
            'age': {
                'prediction': age_pred,
                'rounded': round(age_pred)
            },
            'faces_detected': len(faces),
            'face_locations': faces
        }
    
    def _predict_audio(self, audio_path: str) -> Dict[str, Any]:
        """Make prediction on audio file."""
        # Check if file exists
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        
        # Preprocess audio
        audio_config = self.config['audio']
        features_tensor = preprocess_audio(
            audio_path,
            sample_rate=audio_config['sample_rate'],
            duration=audio_config['duration'],
            n_mels=audio_config['n_mels'],
            n_fft=audio_config['n_fft'],
            hop_length=audio_config['hop_length']
        )
        features_tensor = features_tensor.to(self.device)
        
        # Make prediction
        with torch.no_grad():
            predictions = self.model(features_tensor)
        
        # Process results
        gender_prob = float(predictions['gender'].cpu().numpy()[0])
        age_pred = float(predictions['age'].cpu().numpy()[0])
        
        # Convert gender probability to label
        gender_label = 'Male' if gender_prob > 0.5 else 'Female'
        gender_confidence = gender_prob if gender_prob > 0.5 else (1.0 - gender_prob)
        
        return {
            'gender': {
                'label': gender_label,
                'probability': gender_prob,
                'confidence': gender_confidence
            },
            'age': {
                'prediction': age_pred,
                'rounded': round(age_pred)
            },
            'audio_duration': audio_config['duration'],
            'sample_rate': audio_config['sample_rate']
        }
    
    def predict_batch(self, input_paths: list) -> Dict[str, Any]:
        """
        Make predictions on multiple files.
        
        Args:
            input_paths: List of input file paths
            
        Returns:
            Dictionary containing batch predictions
        """
        results = []
        total_time = 0
        
        for path in input_paths:
            try:
                result = self.predict(path)
                results.append(result)
                total_time += result['inference_time']
            except Exception as e:
                results.append({
                    'input_file': path,
                    'error': str(e),
                    'inference_time': 0
                })
        
        return {
            'results': results,
            'batch_size': len(input_paths),
            'total_time': total_time,
            'average_time': total_time / len(input_paths) if input_paths else 0
        }


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Gender prediction and age estimation inference"
    )
    
    parser.add_argument(
        '--input',
        type=str,
        required=True,
        help='Path to input file (image or audio)'
    )
    
    parser.add_argument(
        '--model',
        type=str,
        required=True,
        choices=['visual', 'audio'],
        help='Model type to use'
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
        '--device',
        type=str,
        default='auto',
        choices=['auto', 'cpu', 'cuda', 'mps'],
        help='Device to use for inference'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default=None,
        help='Path to save results (JSON format)'
    )
    
    parser.add_argument(
        '--batch',
        action='store_true',
        help='Treat input as directory for batch processing'
    )
    
    parser.add_argument(
        '--format',
        type=str,
        default='json',
        choices=['json', 'csv', 'txt'],
        help='Output format'
    )
    
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable verbose output'
    )
    
    return parser.parse_args()


def get_default_config_path(model_type: str) -> str:
    """Get default configuration path for model type."""
    if model_type == 'visual':
        return 'configs/visual_config.yaml'
    elif model_type == 'audio':
        return 'configs/audio_config.yaml'
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def collect_input_files(input_path: str, model_type: str) -> list:
    """Collect input files for batch processing."""
    if model_type == 'visual':
        extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
    elif model_type == 'audio':
        extensions = ['.wav', '.mp3', '.flac', '.ogg', '.m4a']
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    
    files = []
    for ext in extensions:
        files.extend(Path(input_path).glob(f"*{ext}"))
        files.extend(Path(input_path).glob(f"*{ext.upper()}"))
    
    return [str(f) for f in sorted(files)]


def format_output(result: Dict[str, Any], format_type: str) -> str:
    """Format output according to specified format."""
    if format_type == 'json':
        import json
        return json.dumps(result, indent=2)
    
    elif format_type == 'txt':
        if 'results' in result:  # Batch results
            output = f"Batch Results ({result['batch_size']} files)\n"
            output += "=" * 50 + "\n"
            for r in result['results']:
                if 'error' in r:
                    output += f"File: {r['input_file']} - ERROR: {r['error']}\n"
                else:
                    output += f"File: {r['input_file']}\n"
                    output += f"  Gender: {r['gender']['label']} ({r['gender']['confidence']:.2%})\n"
                    output += f"  Age: {r['age']['rounded']} years\n"
                    output += f"  Time: {r['inference_time']:.3f}s\n\n"
        else:  # Single result
            output = f"Input: {result['input_file']}\n"
            output += f"Gender: {result['gender']['label']} ({result['gender']['confidence']:.2%})\n"
            output += f"Age: {result['age']['rounded']} years\n"
            output += f"Inference time: {result['inference_time']:.3f}s\n"
        
        return output
    
    elif format_type == 'csv':
        import csv
        import io
        
        output = io.StringIO()
        writer = csv.writer(output)
        
        if 'results' in result:  # Batch results
            writer.writerow(['file', 'gender', 'gender_prob', 'age', 'inference_time', 'error'])
            for r in result['results']:
                if 'error' in r:
                    writer.writerow([r['input_file'], '', '', '', r['inference_time'], r['error']])
                else:
                    writer.writerow([
                        r['input_file'],
                        r['gender']['label'],
                        f"{r['gender']['probability']:.4f}",
                        r['age']['rounded'],
                        f"{r['inference_time']:.4f}",
                        ''
                    ])
        else:  # Single result
            writer.writerow(['file', 'gender', 'gender_prob', 'age', 'inference_time'])
            writer.writerow([
                result['input_file'],
                result['gender']['label'],
                f"{result['gender']['probability']:.4f}",
                result['age']['rounded'],
                f"{result['inference_time']:.4f}"
            ])
        
        return output.getvalue()
    
    else:
        raise ValueError(f"Unsupported format: {format_type}")


def main():
    """Main inference function."""
    args = parse_arguments()
    
    # Determine config path
    config_path = args.config or get_default_config_path(args.model)
    
    if args.verbose:
        print(f"Model type: {args.model}")
        print(f"Model path: {args.model_path}")
        print(f"Config path: {config_path}")
        print(f"Device: {args.device}")
        print(f"Input: {args.input}")
        print(f"Batch mode: {args.batch}")
    
    # Check if model file exists
    if not os.path.exists(args.model_path):
        print(f"Error: Model file not found: {args.model_path}")
        return 1
    
    # Check if config file exists
    if not os.path.exists(config_path):
        print(f"Error: Config file not found: {config_path}")
        return 1
    
    try:
        # Initialize inference engine
        engine = InferenceEngine(args.model, args.model_path, config_path, args.device)
        
        # Process input
        if args.batch:
            # Batch processing
            if not os.path.isdir(args.input):
                print(f"Error: Input path must be a directory for batch processing: {args.input}")
                return 1
            
            input_files = collect_input_files(args.input, args.model)
            if not input_files:
                print(f"No {args.model} files found in directory: {args.input}")
                return 1
            
            if args.verbose:
                print(f"Processing {len(input_files)} files...")
            
            result = engine.predict_batch(input_files)
            
        else:
            # Single file processing
            if not os.path.exists(args.input):
                print(f"Error: Input file not found: {args.input}")
                return 1
            
            result = engine.predict(args.input)
        
        # Format and output results
        formatted_output = format_output(result, args.format)
        
        if args.output:
            # Save to file
            with open(args.output, 'w') as f:
                f.write(formatted_output)
            print(f"Results saved to: {args.output}")
        else:
            # Print to console
            print(formatted_output)
        
        return 0
        
    except Exception as e:
        print(f"Error during inference: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)