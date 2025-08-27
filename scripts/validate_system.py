#!/usr/bin/env python3
"""
System validation script for the AI Gender Prediction & Age Estimation system.
Tests all components to ensure everything is working correctly.
"""

import os
import sys
import importlib
import traceback
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))


def test_imports():
    """Test that all modules can be imported successfully."""
    print("🔍 Testing module imports...")
    
    modules_to_test = [
        'src.utils.config',
        'src.utils.device', 
        'src.utils.metrics',
        'src.models.visual.cnn_model',
        'src.models.audio.cnn_model',
        'src.data.loaders.visual_loader',
        'src.data.loaders.audio_loader',
        'src.training.trainer',
        'src.inference.predict',
        'src.api.main'
    ]
    
    success_count = 0
    for module_name in modules_to_test:
        try:
            importlib.import_module(module_name)
            print(f"  ✅ {module_name}")
            success_count += 1
        except Exception as e:
            print(f"  ❌ {module_name}: {e}")
    
    print(f"\n📊 Import Results: {success_count}/{len(modules_to_test)} modules imported successfully")
    return success_count == len(modules_to_test)


def test_configurations():
    """Test configuration file loading."""
    print("\n🔧 Testing configuration files...")
    
    config_files = [
        'configs/visual_config.yaml',
        'configs/audio_config.yaml'
    ]
    
    success_count = 0
    for config_file in config_files:
        config_path = project_root / config_file
        if config_path.exists():
            try:
                from src.utils.config import load_config
                config = load_config(str(config_path))
                print(f"  ✅ {config_file}")
                success_count += 1
            except Exception as e:
                print(f"  ❌ {config_file}: {e}")
        else:
            print(f"  ❌ {config_file}: File not found")
    
    print(f"\n📊 Configuration Results: {success_count}/{len(config_files)} configs loaded successfully")
    return success_count == len(config_files)


def test_model_creation():
    """Test model creation without loading weights."""
    print("\n🤖 Testing model creation...")
    
    try:
        from src.utils.config import load_config
        from src.models.visual.cnn_model import VisualModelFactory
        from src.models.audio.cnn_model import AudioModelFactory
        
        success_count = 0
        
        # Test visual model
        try:
            visual_config = load_config(str(project_root / 'configs/visual_config.yaml'))
            visual_model = VisualModelFactory.create_model(visual_config)
            print(f"  ✅ Visual model created ({visual_config['model']['architecture']})")
            success_count += 1
        except Exception as e:
            print(f"  ❌ Visual model creation failed: {e}")
        
        # Test audio model
        try:
            audio_config = load_config(str(project_root / 'configs/audio_config.yaml'))
            audio_model = AudioModelFactory.create_model(audio_config)
            print(f"  ✅ Audio model created ({audio_config['model']['architecture']})")
            success_count += 1
        except Exception as e:
            print(f"  ❌ Audio model creation failed: {e}")
        
        print(f"\n📊 Model Creation Results: {success_count}/2 models created successfully")
        return success_count == 2
        
    except Exception as e:
        print(f"  ❌ Model creation test failed: {e}")
        return False


def test_device_detection():
    """Test device detection and management."""
    print("\n💻 Testing device detection...")
    
    try:
        from src.utils.device import DeviceManager, get_device_info
        
        # Test device manager
        device_manager = DeviceManager('auto')
        print(f"  ✅ Device manager created: {device_manager.device}")
        
        # Test device info
        device_info = get_device_info()
        print(f"  ✅ Device info retrieved")
        print(f"    - CPU cores: {device_info['cpu']['cores']}")
        print(f"    - CUDA available: {device_info['cuda']['available']}")
        print(f"    - MPS available: {device_info['mps']['available']}")
        
        return True
        
    except Exception as e:
        print(f"  ❌ Device detection failed: {e}")
        return False


def test_data_loaders():
    """Test data loader creation (without actual data)."""
    print("\n📂 Testing data loader creation...")
    
    try:
        from src.utils.config import load_config
        from src.data.loaders.visual_loader import VisualDataLoader
        from src.data.loaders.audio_loader import AudioDataLoader
        
        success_count = 0
        
        # Test visual data loader
        try:
            visual_config = load_config(str(project_root / 'configs/visual_config.yaml'))
            visual_loader = VisualDataLoader(visual_config)
            print(f"  ✅ Visual data loader created")
            success_count += 1
        except Exception as e:
            print(f"  ❌ Visual data loader failed: {e}")
        
        # Test audio data loader
        try:
            audio_config = load_config(str(project_root / 'configs/audio_config.yaml'))
            audio_loader = AudioDataLoader(audio_config)
            print(f"  ✅ Audio data loader created")
            success_count += 1
        except Exception as e:
            print(f"  ❌ Audio data loader failed: {e}")
        
        print(f"\n📊 Data Loader Results: {success_count}/2 loaders created successfully")
        return success_count == 2
        
    except Exception as e:
        print(f"  ❌ Data loader test failed: {e}")
        return False


def test_inference_pipeline():
    """Test inference pipeline setup (without trained models)."""
    print("\n🔮 Testing inference pipeline...")
    
    try:
        from src.inference.predict import InferenceEngine
        
        # This will fail without trained models, but should test the basic structure
        print("  ℹ️  Inference engine requires trained models - structure test only")
        print("  ✅ Inference module imports successfully")
        
        return True
        
    except Exception as e:
        print(f"  ❌ Inference pipeline test failed: {e}")
        return False


def test_api_structure():
    """Test API structure (without starting server)."""
    print("\n🌐 Testing API structure...")
    
    try:
        from src.api.main import app
        
        # Test that FastAPI app is created
        print(f"  ✅ FastAPI app created")
        print(f"    - Title: {app.title}")
        print(f"    - Version: {app.version}")
        
        return True
        
    except Exception as e:
        print(f"  ❌ API structure test failed: {e}")
        return False


def test_file_structure():
    """Test that all required files and directories exist."""
    print("\n📁 Testing file structure...")
    
    required_files = [
        'src/__init__.py',
        'src/models/__init__.py',
        'src/models/visual/__init__.py',
        'src/models/visual/cnn_model.py',
        'src/models/audio/__init__.py',
        'src/models/audio/cnn_model.py',
        'src/data/__init__.py',
        'src/data/loaders/visual_loader.py',
        'src/data/loaders/audio_loader.py',
        'src/training/__init__.py',
        'src/training/trainer.py',
        'src/training/train_visual.py',
        'src/training/train_audio.py',
        'src/inference/__init__.py',
        'src/inference/predict.py',
        'src/api/__init__.py',
        'src/api/main.py',
        'src/utils/__init__.py',
        'src/utils/config.py',
        'src/utils/device.py',
        'src/utils/metrics.py',
        'scripts/__init__.py',
        'scripts/prepare_data.py',
        'scripts/evaluate_model.py',
        'notebooks/__init__.py',
        'notebooks/demo.ipynb',
        'configs/visual_config.yaml',
        'configs/audio_config.yaml',
        'requirements.txt',
        'README.md'
    ]
    
    missing_files = []
    for file_path in required_files:
        full_path = project_root / file_path
        if not full_path.exists():
            missing_files.append(file_path)
        else:
            print(f"  ✅ {file_path}")
    
    if missing_files:
        print(f"\n❌ Missing files:")
        for file_path in missing_files:
            print(f"  - {file_path}")
    
    success_rate = (len(required_files) - len(missing_files)) / len(required_files)
    print(f"\n📊 File Structure Results: {len(required_files) - len(missing_files)}/{len(required_files)} files found ({success_rate:.1%})")
    
    return len(missing_files) == 0


def test_dependencies():
    """Test that all required dependencies are available."""
    print("\n📦 Testing dependencies...")
    
    required_packages = [
        'torch',
        'torchvision', 
        'numpy',
        'pandas',
        'matplotlib',
        'seaborn',
        'scikit-learn',
        'opencv-python',
        'Pillow',
        'librosa',
        'soundfile',
        'fastapi',
        'uvicorn',
        'pyyaml',
        'tqdm'
    ]
    
    missing_packages = []
    for package in required_packages:
        try:
            # Try to import the package
            if package == 'opencv-python':
                importlib.import_module('cv2')
            elif package == 'Pillow':
                importlib.import_module('PIL')
            elif package == 'scikit-learn':
                importlib.import_module('sklearn')
            else:
                importlib.import_module(package)
            print(f"  ✅ {package}")
        except ImportError:
            missing_packages.append(package)
            print(f"  ❌ {package}")
    
    if missing_packages:
        print(f"\n❌ Missing packages: {', '.join(missing_packages)}")
        print("Install with: pip install -r requirements.txt")
    
    success_rate = (len(required_packages) - len(missing_packages)) / len(required_packages)
    print(f"\n📊 Dependency Results: {len(required_packages) - len(missing_packages)}/{len(required_packages)} packages available ({success_rate:.1%})")
    
    return len(missing_packages) == 0


def main():
    """Run all validation tests."""
    print("🧪 AI GENDER & AGE PREDICTION SYSTEM VALIDATION")
    print("=" * 60)
    
    tests = [
        ("File Structure", test_file_structure),
        ("Dependencies", test_dependencies),
        ("Module Imports", test_imports),
        ("Configurations", test_configurations),
        ("Device Detection", test_device_detection),
        ("Model Creation", test_model_creation),
        ("Data Loaders", test_data_loaders),
        ("Inference Pipeline", test_inference_pipeline),
        ("API Structure", test_api_structure)
    ]
    
    results = []
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"\n❌ {test_name} test crashed: {e}")
            traceback.print_exc()
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 60)
    print("📋 VALIDATION SUMMARY")
    print("=" * 60)
    
    passed = 0
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status}: {test_name}")
        if result:
            passed += 1
    
    success_rate = passed / len(results)
    print(f"\n🎯 Overall Results: {passed}/{len(results)} tests passed ({success_rate:.1%})")
    
    if success_rate >= 0.8:
        print("\n🎉 System validation mostly successful!")
        print("   Ready for development and testing.")
    elif success_rate >= 0.6:
        print("\n⚠️  System partially validated.")
        print("   Some components need attention.")
    else:
        print("\n❌ System validation failed.")
        print("   Multiple issues need to be resolved.")
    
    print("\n📚 Next Steps:")
    if success_rate >= 0.8:
        print("1. Prepare your training data")
        print("2. Run: python scripts/prepare_data.py --action setup")
        print("3. Train models with your data")
        print("4. Test inference and API endpoints")
    else:
        print("1. Install missing dependencies: pip install -r requirements.txt")
        print("2. Resolve import errors")
        print("3. Re-run validation")
    
    return 0 if success_rate >= 0.8 else 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)