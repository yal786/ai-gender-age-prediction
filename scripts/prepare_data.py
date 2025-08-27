#!/usr/bin/env python3
"""
Data preparation utilities for organizing visual and audio datasets.
Creates necessary directory structure and CSV label files.
"""

import os
import csv
import argparse
from pathlib import Path
from typing import List, Dict, Any, Tuple
import random


def create_directory_structure(data_root: str):
    """
    Create the required directory structure for training data.
    
    Args:
        data_root: Root directory for data
    """
    directories = [
        # Visual data directories
        'visual/train/images',
        'visual/val/images', 
        'visual/test/images',
        
        # Audio data directories
        'audio/train/audio_files',
        'audio/val/audio_files',
        'audio/test/audio_files',
        
        # Model storage
        'models/visual',
        'models/audio',
        
        # Outputs
        'outputs/visual',
        'outputs/audio'
    ]
    
    for directory in directories:
        os.makedirs(os.path.join(data_root, directory), exist_ok=True)
        print(f"Created directory: {os.path.join(data_root, directory)}")


def create_sample_visual_csv(output_path: str, num_samples: int = 100):
    """
    Create a sample CSV file for visual data with dummy entries.
    
    Args:
        output_path: Path to save the CSV file
        num_samples: Number of sample entries to create
    """
    # Sample data
    sample_names = [
        'person_001.jpg', 'person_002.jpg', 'face_001.png', 'portrait_001.jpg',
        'img_001.jpeg', 'photo_001.jpg', 'headshot_001.png', 'selfie_001.jpg'
    ]
    
    data = []
    for i in range(num_samples):
        # Generate random data for demonstration
        image_name = f"sample_{i+1:03d}.jpg"
        gender = random.choice([0, 1])  # 0: Female, 1: Male
        age = random.randint(18, 80)
        
        data.append({
            'image_name': image_name,
            'gender': gender,
            'age': age
        })
    
    # Write CSV file
    with open(output_path, 'w', newline='', encoding='utf-8') as csvfile:
        fieldnames = ['image_name', 'gender', 'age']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        
        writer.writeheader()
        for row in data:
            writer.writerow(row)
    
    print(f"Created sample visual CSV with {num_samples} entries: {output_path}")


def create_sample_audio_csv(output_path: str, num_samples: int = 100):
    """
    Create a sample CSV file for audio data with dummy entries.
    
    Args:
        output_path: Path to save the CSV file
        num_samples: Number of sample entries to create
    """
    data = []
    for i in range(num_samples):
        # Generate random data for demonstration
        audio_name = f"voice_{i+1:03d}.wav"
        gender = random.choice([0, 1])  # 0: Female, 1: Male
        age = random.randint(18, 80)
        
        data.append({
            'audio_name': audio_name,
            'gender': gender,
            'age': age
        })
    
    # Write CSV file
    with open(output_path, 'w', newline='', encoding='utf-8') as csvfile:
        fieldnames = ['audio_name', 'gender', 'age']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        
        writer.writeheader()
        for row in data:
            writer.writerow(row)
    
    print(f"Created sample audio CSV with {num_samples} entries: {output_path}")


def validate_visual_dataset(data_root: str) -> Dict[str, Any]:
    """
    Validate visual dataset structure and files.
    
    Args:
        data_root: Root directory for data
        
    Returns:
        Validation report
    """
    report = {
        'valid': True,
        'issues': [],
        'statistics': {}
    }
    
    splits = ['train', 'val', 'test']
    
    for split in splits:
        images_dir = os.path.join(data_root, 'visual', split, 'images')
        csv_file = os.path.join(data_root, 'visual', split, 'labels.csv')
        
        # Check if directories and files exist
        if not os.path.exists(images_dir):
            report['issues'].append(f"Missing images directory: {images_dir}")
            report['valid'] = False
            continue
            
        if not os.path.exists(csv_file):
            report['issues'].append(f"Missing CSV file: {csv_file}")
            report['valid'] = False
            continue
        
        # Count images
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        image_files = []
        for ext in image_extensions:
            image_files.extend(Path(images_dir).glob(f"*{ext}"))
            image_files.extend(Path(images_dir).glob(f"*{ext.upper()}"))
        
        # Read CSV
        try:
            with open(csv_file, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                csv_entries = list(reader)
        except Exception as e:
            report['issues'].append(f"Error reading CSV {csv_file}: {e}")
            report['valid'] = False
            continue
        
        # Statistics
        report['statistics'][split] = {
            'images_found': len(image_files),
            'csv_entries': len(csv_entries),
            'gender_distribution': {},
            'age_range': {}
        }
        
        # Analyze CSV data
        if csv_entries:
            genders = [int(row['gender']) for row in csv_entries if 'gender' in row]
            ages = [int(row['age']) for row in csv_entries if 'age' in row and row['age'].isdigit()]
            
            report['statistics'][split]['gender_distribution'] = {
                'female': genders.count(0),
                'male': genders.count(1)
            }
            
            if ages:
                report['statistics'][split]['age_range'] = {
                    'min': min(ages),
                    'max': max(ages),
                    'mean': sum(ages) / len(ages)
                }
        
        # Check file consistency
        csv_filenames = [row['image_name'] for row in csv_entries if 'image_name' in row]
        actual_filenames = [f.name for f in image_files]
        
        missing_images = set(csv_filenames) - set(actual_filenames)
        missing_labels = set(actual_filenames) - set(csv_filenames)
        
        if missing_images:
            report['issues'].append(f"{split}: {len(missing_images)} images listed in CSV but not found")
        
        if missing_labels:
            report['issues'].append(f"{split}: {len(missing_labels)} images found but not in CSV")
    
    return report


def validate_audio_dataset(data_root: str) -> Dict[str, Any]:
    """
    Validate audio dataset structure and files.
    
    Args:
        data_root: Root directory for data
        
    Returns:
        Validation report
    """
    report = {
        'valid': True,
        'issues': [],
        'statistics': {}
    }
    
    splits = ['train', 'val', 'test']
    
    for split in splits:
        audio_dir = os.path.join(data_root, 'audio', split, 'audio_files')
        csv_file = os.path.join(data_root, 'audio', split, 'labels.csv')
        
        # Check if directories and files exist
        if not os.path.exists(audio_dir):
            report['issues'].append(f"Missing audio directory: {audio_dir}")
            report['valid'] = False
            continue
            
        if not os.path.exists(csv_file):
            report['issues'].append(f"Missing CSV file: {csv_file}")
            report['valid'] = False
            continue
        
        # Count audio files
        audio_extensions = ['.wav', '.mp3', '.flac', '.ogg', '.m4a']
        audio_files = []
        for ext in audio_extensions:
            audio_files.extend(Path(audio_dir).glob(f"*{ext}"))
            audio_files.extend(Path(audio_dir).glob(f"*{ext.upper()}"))
        
        # Read CSV
        try:
            with open(csv_file, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                csv_entries = list(reader)
        except Exception as e:
            report['issues'].append(f"Error reading CSV {csv_file}: {e}")
            report['valid'] = False
            continue
        
        # Statistics
        report['statistics'][split] = {
            'audio_found': len(audio_files),
            'csv_entries': len(csv_entries),
            'gender_distribution': {},
            'age_range': {}
        }
        
        # Analyze CSV data
        if csv_entries:
            genders = [int(row['gender']) for row in csv_entries if 'gender' in row]
            ages = [int(row['age']) for row in csv_entries if 'age' in row and row['age'].isdigit()]
            
            report['statistics'][split]['gender_distribution'] = {
                'female': genders.count(0),
                'male': genders.count(1)
            }
            
            if ages:
                report['statistics'][split]['age_range'] = {
                    'min': min(ages),
                    'max': max(ages),
                    'mean': sum(ages) / len(ages)
                }
        
        # Check file consistency
        csv_filenames = [row['audio_name'] for row in csv_entries if 'audio_name' in row]
        actual_filenames = [f.name for f in audio_files]
        
        missing_audio = set(csv_filenames) - set(actual_filenames)
        missing_labels = set(actual_filenames) - set(csv_filenames)
        
        if missing_audio:
            report['issues'].append(f"{split}: {len(missing_audio)} audio files listed in CSV but not found")
        
        if missing_labels:
            report['issues'].append(f"{split}: {len(missing_labels)} audio files found but not in CSV")
    
    return report


def print_validation_report(report: Dict[str, Any], data_type: str):
    """
    Print validation report in a readable format.
    
    Args:
        report: Validation report
        data_type: Type of data ('visual' or 'audio')
    """
    print(f"\n=== {data_type.upper()} DATASET VALIDATION REPORT ===")
    print(f"Status: {'VALID' if report['valid'] else 'INVALID'}")
    
    if report['issues']:
        print(f"\nIssues found ({len(report['issues'])}):")
        for issue in report['issues']:
            print(f"  - {issue}")
    
    print(f"\nDataset Statistics:")
    for split, stats in report['statistics'].items():
        print(f"\n{split.upper()}:")
        file_type = 'images_found' if data_type == 'visual' else 'audio_found'
        print(f"  Files found: {stats.get(file_type, 0)}")
        print(f"  CSV entries: {stats.get('csv_entries', 0)}")
        
        gender_dist = stats.get('gender_distribution', {})
        if gender_dist:
            total = gender_dist.get('female', 0) + gender_dist.get('male', 0)
            print(f"  Gender distribution:")
            print(f"    Female: {gender_dist.get('female', 0)} ({gender_dist.get('female', 0)/total*100:.1f}%)")
            print(f"    Male: {gender_dist.get('male', 0)} ({gender_dist.get('male', 0)/total*100:.1f}%)")
        
        age_range = stats.get('age_range', {})
        if age_range:
            print(f"  Age range: {age_range.get('min', 0)}-{age_range.get('max', 0)} (mean: {age_range.get('mean', 0):.1f})")


def create_api_config():
    """Create API configuration file."""
    api_config = {
        'visual': {
            'enabled': True,
            'model_path': 'models/visual/best_model.pth',
            'config_path': 'configs/visual_config.yaml'
        },
        'audio': {
            'enabled': True,
            'model_path': 'models/audio/best_model.pth',
            'config_path': 'configs/audio_config.yaml'
        },
        'api': {
            'max_file_size': 10485760,  # 10 MB
            'allowed_image_types': ['image/jpeg', 'image/png', 'image/bmp'],
            'allowed_audio_types': ['audio/wav', 'audio/mpeg', 'audio/flac']
        }
    }
    
    import yaml
    with open('configs/api_config.yaml', 'w') as f:
        yaml.dump(api_config, f, default_flow_style=False, indent=2)
    
    print("Created API configuration file: configs/api_config.yaml")


def main():
    """Main function for data preparation."""
    parser = argparse.ArgumentParser(description="Data preparation utilities")
    
    parser.add_argument(
        '--action',
        type=str,
        required=True,
        choices=['setup', 'create-samples', 'validate', 'all'],
        help='Action to perform'
    )
    
    parser.add_argument(
        '--data-root',
        type=str,
        default='data',
        help='Root directory for data'
    )
    
    parser.add_argument(
        '--samples',
        type=int,
        default=100,
        help='Number of sample entries to create'
    )
    
    args = parser.parse_args()
    
    if args.action in ['setup', 'all']:
        print("Setting up directory structure...")
        create_directory_structure(args.data_root)
        create_api_config()
    
    if args.action in ['create-samples', 'all']:
        print("Creating sample CSV files...")
        
        # Visual samples
        for split in ['train', 'val', 'test']:
            csv_path = os.path.join(args.data_root, 'visual', split, 'labels.csv')
            os.makedirs(os.path.dirname(csv_path), exist_ok=True)
            create_sample_visual_csv(csv_path, args.samples)
        
        # Audio samples
        for split in ['train', 'val', 'test']:
            csv_path = os.path.join(args.data_root, 'audio', split, 'labels.csv')
            os.makedirs(os.path.dirname(csv_path), exist_ok=True)
            create_sample_audio_csv(csv_path, args.samples)
    
    if args.action in ['validate', 'all']:
        print("Validating datasets...")
        
        # Validate visual dataset
        visual_report = validate_visual_dataset(args.data_root)
        print_validation_report(visual_report, 'visual')
        
        # Validate audio dataset
        audio_report = validate_audio_dataset(args.data_root)
        print_validation_report(audio_report, 'audio')
    
    print("\nData preparation completed!")
    print(f"\nNext steps:")
    print(f"1. Add your actual image files to: {args.data_root}/visual/{{train,val,test}}/images/")
    print(f"2. Add your actual audio files to: {args.data_root}/audio/{{train,val,test}}/audio_files/")
    print(f"3. Update the CSV files with correct filenames and labels")
    print(f"4. Run validation again to ensure everything is correct")
    print(f"5. Start training with: python src/training/train_visual.py --data-root {args.data_root}")


if __name__ == "__main__":
    main()