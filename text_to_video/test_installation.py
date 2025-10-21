"""
Installation verification script
Run this to check if all dependencies are properly installed
"""

import sys

def test_imports():
    """Test if critical packages can be imported"""
    print("=" * 60)
    print("Testing Package Imports...")
    print("=" * 60)
    
    tests = []
    
    # Test Python version
    print(f"\nPython version: {sys.version}")
    python_version = sys.version_info
    if python_version >= (3, 8) and python_version < (3, 12):
        print("✓ Python version is compatible")
        tests.append(True)
    else:
        print("✗ Python version should be between 3.8 and 3.11")
        tests.append(False)
    
    # Test NumPy
    try:
        import numpy as np
        print(f"\n✓ NumPy {np.__version__} imported successfully")
        if np.__version__.startswith('1.'):
            print("  ✓ NumPy 1.x (compatible)")
            tests.append(True)
        else:
            print(f"  ⚠ NumPy 2.x detected - may cause compatibility issues")
            print("    Consider downgrading: pip install 'numpy<2.0.0'")
            tests.append(False)
    except ImportError as e:
        print(f"\n✗ NumPy import failed: {e}")
        tests.append(False)
    
    # Test PyTorch
    try:
        import torch
        print(f"\n✓ PyTorch {torch.__version__} imported successfully")
        print(f"  - CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"  - CUDA version: {torch.version.cuda}")
            print(f"  - GPU device: {torch.cuda.get_device_name(0)}")
            print(f"  - GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        tests.append(True)
    except ImportError as e:
        print(f"\n✗ PyTorch import failed: {e}")
        tests.append(False)
    
    # Test Diffusers
    try:
        from diffusers import DiffusionPipeline
        import diffusers
        print(f"\n✓ Diffusers {diffusers.__version__} imported successfully")
        print("  - DiffusionPipeline available")
        tests.append(True)
    except ImportError as e:
        print(f"\n✗ Diffusers import failed: {e}")
        print("  This is likely due to NumPy version incompatibility")
        print("  Try: pip uninstall numpy -y && pip install 'numpy<2.0.0'")
        tests.append(False)
    
    # Test Transformers
    try:
        import transformers
        print(f"\n✓ Transformers {transformers.__version__} imported successfully")
        tests.append(True)
    except ImportError as e:
        print(f"\n✗ Transformers import failed: {e}")
        tests.append(False)
    
    # Test other packages
    optional_packages = [
        ('opencv-python', 'cv2'),
        ('imageio', 'imageio'),
        ('pillow', 'PIL'),
        ('accelerate', 'accelerate'),
    ]
    
    print("\n" + "=" * 60)
    print("Optional Packages:")
    print("=" * 60)
    
    for package_name, import_name in optional_packages:
        try:
            module = __import__(import_name)
            version = getattr(module, '__version__', 'unknown')
            print(f"✓ {package_name}: {version}")
        except ImportError:
            print(f"⚠ {package_name}: Not installed (optional)")
    
    # Summary
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    
    passed = sum(tests)
    total = len(tests)
    print(f"\nTests passed: {passed}/{total}")
    
    if passed == total:
        print("\n✓ All critical packages are working!")
        print("  You should be able to run the inference scripts.")
    else:
        print("\n✗ Some packages failed to import.")
        print("  Please check the errors above and:")
        print("  1. Ensure NumPy 1.x is installed: pip install 'numpy<2.0.0'")
        print("  2. Reinstall failed packages: pip install --force-reinstall <package>")
        print("  3. Check TROUBLESHOOTING.md for detailed solutions")
    
    return passed == total


if __name__ == "__main__":
    try:
        success = test_imports()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"\n\nUnexpected error during testing: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
