"""
Test Depth Estimation Installation
Quick script to verify all dependencies are installed correctly
"""

import sys

def test_imports():
    """Test all required imports"""
    print("Testing imports...")
    
    try:
        import torch
        print(f"✓ PyTorch {torch.__version__}")
    except ImportError:
        print("✗ PyTorch not installed")
        return False
    
    try:
        import transformers
        print(f"✓ Transformers {transformers.__version__}")
    except ImportError:
        print("✗ Transformers not installed")
        return False
    
    try:
        import PIL
        print(f"✓ Pillow {PIL.__version__}")
    except ImportError:
        print("✗ Pillow not installed")
        return False
    
    try:
        import numpy
        print(f"✓ NumPy {numpy.__version__}")
    except ImportError:
        print("✗ NumPy not installed")
        return False
    
    try:
        import matplotlib
        print(f"✓ Matplotlib {matplotlib.__version__}")
    except ImportError:
        print("✗ Matplotlib not installed")
        return False
    
    return True


def test_cuda():
    """Test CUDA availability"""
    import torch
    
    print("\nTesting CUDA...")
    
    if torch.cuda.is_available():
        print(f"✓ CUDA available")
        print(f"  CUDA version: {torch.version.cuda}")
        print(f"  Number of GPUs: {torch.cuda.device_count()}")
        
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
            print(f"    Memory: {props.total_memory / 1024**3:.1f} GB")
        
        return True
    else:
        print("⚠ CUDA not available (CPU mode will be used)")
        return False


def test_model_loading():
    """Test loading a small model"""
    print("\nTesting model loading...")
    
    try:
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        
        print("Loading test model (depth-anything-small)...")
        model_name = "depth-anything/Depth-Anything-V2-Small-hf"
        
        processor = AutoImageProcessor.from_pretrained(model_name)
        model = AutoModelForDepthEstimation.from_pretrained(model_name)
        
        print("✓ Model loaded successfully")
        
        # Test inference on dummy data
        import torch
        from PIL import Image
        import numpy as np
        
        print("Testing inference...")
        
        # Create dummy image
        dummy_image = Image.fromarray(np.random.randint(0, 255, (256, 256, 3), dtype=np.uint8))
        
        inputs = processor(images=dummy_image, return_tensors="pt")
        
        with torch.no_grad():
            outputs = model(**inputs)
        
        print("✓ Inference successful")
        
        return True
        
    except Exception as e:
        print(f"✗ Model loading failed: {e}")
        return False


def main():
    """Run all tests"""
    print("="*60)
    print("Depth Estimation Installation Test")
    print("="*60 + "\n")
    
    # Test imports
    if not test_imports():
        print("\n❌ Some dependencies are missing")
        print("Install with: pip install -r requirements.txt")
        return False
    
    # Test CUDA
    has_cuda = test_cuda()
    
    # Test model loading
    if not test_model_loading():
        print("\n❌ Model loading failed")
        print("Check your internet connection and Hugging Face access")
        return False
    
    print("\n" + "="*60)
    print("✅ All tests passed!")
    print("="*60)
    
    if has_cuda:
        print("\n🚀 Ready to use with GPU acceleration!")
    else:
        print("\n💻 Ready to use with CPU (slower)")
    
    print("\nQuick start:")
    print("  python simple_depth_estimation.py --image your_image.jpg")
    print("\nFor help:")
    print("  python multi_gpu_depth_estimation.py --help")
    
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
