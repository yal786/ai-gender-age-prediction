#!/usr/bin/env python3
"""
Demo script showing how to use the AI Gender Prediction & Age Estimation system.
"""

import requests
import json
import time
from pathlib import Path


def test_api_health():
    """Test API health endpoint."""
    print("🏥 Testing API Health...")
    try:
        response = requests.get("http://127.0.0.1:8000/health", timeout=5)
        if response.status_code == 200:
            health_data = response.json()
            print("✅ API is healthy!")
            print(f"   Status: {health_data['status']}")
            print(f"   Version: {health_data['version']}")
            print(f"   Visual model loaded: {health_data['models_loaded']['visual']}")
            print(f"   Audio model loaded: {health_data['models_loaded']['audio']}")
            return True
        else:
            print(f"❌ API health check failed: {response.status_code}")
            return False
    except requests.exceptions.RequestException as e:
        print(f"❌ Cannot connect to API: {e}")
        return False


def test_visual_prediction_demo():
    """Test visual prediction with demo data."""
    print("\n🖼️  Testing Visual Prediction (Demo Mode)...")
    try:
        # Test with demo mode (no actual image file needed)
        response = requests.post(
            "http://127.0.0.1:8000/predict/visual",
            params={"demo": True},
            timeout=10
        )
        
        if response.status_code == 200:
            result = response.json()
            print("✅ Visual prediction successful!")
            print(f"   Gender: {result['gender']['label']} (confidence: {result['gender']['confidence']:.2f})")
            print(f"   Age: {result['age']['rounded']} years (raw: {result['age']['raw']:.1f})")
            print(f"   Inference time: {result['inference_time']:.3f}s")
            return True
        else:
            print(f"❌ Visual prediction failed: {response.status_code}")
            print(f"   Error: {response.text}")
            return False
    except requests.exceptions.RequestException as e:
        print(f"❌ Visual prediction request failed: {e}")
        return False


def test_audio_prediction_demo():
    """Test audio prediction with demo data."""
    print("\n🎵 Testing Audio Prediction (Demo Mode)...")
    try:
        # Test with demo mode (no actual audio file needed)
        response = requests.post(
            "http://127.0.0.1:8000/predict/audio",
            params={"demo": True},
            timeout=10
        )
        
        if response.status_code == 200:
            result = response.json()
            print("✅ Audio prediction successful!")
            print(f"   Gender: {result['gender']['label']} (confidence: {result['gender']['confidence']:.2f})")
            print(f"   Age: {result['age']['rounded']} years (raw: {result['age']['raw']:.1f})")
            print(f"   Inference time: {result['inference_time']:.3f}s")
            return True
        else:
            print(f"❌ Audio prediction failed: {response.status_code}")
            print(f"   Error: {response.text}")
            return False
    except requests.exceptions.RequestException as e:
        print(f"❌ Audio prediction request failed: {e}")
        return False


def test_batch_prediction_demo():
    """Test batch prediction with demo data."""
    print("\n📦 Testing Batch Prediction (Demo Mode)...")
    try:
        # Test batch prediction with demo data
        response = requests.post(
            "http://127.0.0.1:8000/predict/batch",
            json={
                "items": [
                    {"type": "visual", "demo": True},
                    {"type": "audio", "demo": True},
                    {"type": "visual", "demo": True}
                ]
            },
            timeout=15
        )
        
        if response.status_code == 200:
            result = response.json()
            print("✅ Batch prediction successful!")
            print(f"   Processed {len(result['results'])} items")
            print(f"   Total time: {result['total_time']:.3f}s")
            print(f"   Average time per item: {result['average_time']:.3f}s")
            
            for i, item_result in enumerate(result['results']):
                print(f"   Item {i+1}: {item_result['gender']['label']}, {item_result['age']['rounded']} years")
            return True
        else:
            print(f"❌ Batch prediction failed: {response.status_code}")
            print(f"   Error: {response.text}")
            return False
    except requests.exceptions.RequestException as e:
        print(f"❌ Batch prediction request failed: {e}")
        return False


def show_api_endpoints():
    """Show available API endpoints."""
    print("\n🌐 Available API Endpoints:")
    print("   GET  /                     - Main interface")
    print("   GET  /health               - Health check")
    print("   GET  /docs                 - Interactive API documentation")
    print("   POST /predict/visual       - Visual prediction (image upload)")
    print("   POST /predict/audio        - Audio prediction (audio upload)")
    print("   POST /predict/batch        - Batch predictions")
    print("   GET  /models/info          - Model information")
    print("   GET  /models/performance   - Model performance metrics")


def show_usage_examples():
    """Show usage examples."""
    print("\n📚 Usage Examples:")
    print("\n1. Python API Usage:")
    print("""
import requests

# Upload image for prediction
with open('image.jpg', 'rb') as f:
    response = requests.post('http://127.0.0.1:8000/predict/visual', files={'file': f})
    result = response.json()
    print(f"Gender: {result['gender']['label']}, Age: {result['age']['rounded']}")

# Upload audio for prediction  
with open('audio.wav', 'rb') as f:
    response = requests.post('http://127.0.0.1:8000/predict/audio', files={'file': f})
    result = response.json()
    print(f"Gender: {result['gender']['label']}, Age: {result['age']['rounded']}")
""")
    
    print("\n2. cURL Examples:")
    print("""
# Health check
curl http://127.0.0.1:8000/health

# Visual prediction (demo)
curl -X POST "http://127.0.0.1:8000/predict/visual?demo=true"

# Audio prediction (demo)
curl -X POST "http://127.0.0.1:8000/predict/audio?demo=true"

# Upload image file
curl -X POST -F "file=@image.jpg" http://127.0.0.1:8000/predict/visual

# Upload audio file
curl -X POST -F "file=@audio.wav" http://127.0.0.1:8000/predict/audio
""")


def main():
    """Run the demo."""
    print("🚀 AI GENDER PREDICTION & AGE ESTIMATION SYSTEM DEMO")
    print("=" * 60)
    
    # Test API health
    if not test_api_health():
        print("\n❌ API is not running. Please start it with:")
        print("   uvicorn src.api.main:app --host 127.0.0.1 --port 8000")
        return
    
    # Run demo tests
    tests = [
        test_visual_prediction_demo,
        test_audio_prediction_demo,
        test_batch_prediction_demo
    ]
    
    results = []
    for test_func in tests:
        try:
            result = test_func()
            results.append(result)
            time.sleep(1)  # Brief pause between tests
        except Exception as e:
            print(f"❌ Test failed with exception: {e}")
            results.append(False)
    
    # Summary
    print("\n" + "=" * 60)
    print("📋 DEMO SUMMARY")
    print("=" * 60)
    
    passed = sum(results)
    total = len(results)
    
    print(f"🎯 Tests passed: {passed}/{total} ({passed/total:.1%})")
    
    if passed == total:
        print("\n🎉 All demo tests passed! The system is working correctly.")
    elif passed > 0:
        print("\n⚠️  Some tests passed. The system is partially functional.")
    else:
        print("\n❌ No tests passed. Please check the system configuration.")
    
    # Show additional information
    show_api_endpoints()
    show_usage_examples()
    
    print("\n🌐 Web Interfaces:")
    print("   Main Interface: http://127.0.0.1:8000")
    print("   API Documentation: http://127.0.0.1:8000/docs")
    print("   Alternative Docs: http://127.0.0.1:8000/redoc")
    
    print("\n📖 For more information, see:")
    print("   - README.md for detailed documentation")
    print("   - notebooks/demo.ipynb for interactive examples")
    print("   - configs/ for model configurations")


if __name__ == "__main__":
    main()
