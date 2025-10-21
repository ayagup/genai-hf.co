"""
Quick Diagnostic and Fix Script for Image-to-Image Pipeline
Run this to diagnose and fix common download issues
"""

import os
import sys
import shutil
import requests
from pathlib import Path

def print_section(title):
    """Print a section header."""
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)

def check_disk_space():
    """Check available disk space."""
    print_section("💾 DISK SPACE CHECK")
    
    disk = shutil.disk_usage("/")
    free_gb = disk.free / (1024**3)
    total_gb = disk.total / (1024**3)
    used_gb = disk.used / (1024**3)
    
    print(f"Total: {total_gb:.1f} GB")
    print(f"Used:  {used_gb:.1f} GB")
    print(f"Free:  {free_gb:.1f} GB")
    
    if free_gb < 5:
        print("\n❌ CRITICAL: Less than 5GB free!")
        print("   Each model needs ~3-4GB")
        return False
    elif free_gb < 10:
        print("\n⚠️  WARNING: Less than 10GB free")
        print("   Recommended: 10GB+ for multiple models")
        return True
    else:
        print("\n✅ Sufficient disk space")
        return True

def check_internet():
    """Check internet connection to HuggingFace."""
    print_section("🌐 INTERNET CONNECTION CHECK")
    
    # Test general internet
    print("Testing general internet...")
    try:
        response = requests.get("https://www.google.com", timeout=5)
        print("✅ General internet: OK")
    except Exception as e:
        print(f"❌ No internet connection: {e}")
        return False
    
    # Test HuggingFace
    print("\nTesting HuggingFace...")
    try:
        response = requests.get("https://huggingface.co", timeout=10)
        print(f"✅ HuggingFace reachable (status: {response.status_code})")
    except Exception as e:
        print(f"❌ Cannot reach HuggingFace: {e}")
        print("   Try: VPN, proxy, or wait and retry")
        return False
    
    # Test model API
    print("\nTesting model API...")
    try:
        response = requests.get(
            "https://huggingface.co/api/models/runwayml/stable-diffusion-v1-5",
            timeout=10
        )
        if response.status_code == 200:
            print("✅ Model API: OK")
            return True
        else:
            print(f"⚠️  Model API returned: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Model API error: {e}")
        return False

def check_cache():
    """Check HuggingFace cache."""
    print_section("📦 CACHE CHECK")
    
    cache_dir = Path.home() / ".cache" / "huggingface" / "hub"
    
    if not cache_dir.exists():
        print("📁 No cache directory yet (first time)")
        print(f"   Will be created at: {cache_dir}")
        return []
    
    # Find cached models
    cached_models = list(cache_dir.glob("models--*"))
    
    if not cached_models:
        print("📁 Cache directory exists but empty")
        return []
    
    print(f"📦 Found {len(cached_models)} cached model(s):\n")
    
    model_info = []
    for model_dir in cached_models:
        name = model_dir.name.replace("models--", "").replace("--", "/")
        
        # Calculate size
        try:
            size_mb = sum(
                f.stat().st_size for f in model_dir.rglob("*") if f.is_file()
            ) / (1024 * 1024)
            
            # Check if complete (has all required files)
            snapshots = list(model_dir.glob("snapshots/*"))
            is_complete = len(snapshots) > 0
            
            status = "✅ Complete" if is_complete else "⚠️  Incomplete"
            print(f"  • {name}")
            print(f"    Size: {size_mb:.1f} MB | {status}")
            
            model_info.append({
                'name': name,
                'size_mb': size_mb,
                'complete': is_complete,
                'path': model_dir
            })
        except Exception as e:
            print(f"  • {name} (error reading: {e})")
    
    return model_info

def check_dependencies():
    """Check if required packages are installed."""
    print_section("📚 DEPENDENCIES CHECK")
    
    required = {
        'torch': 'PyTorch',
        'diffusers': 'Diffusers',
        'transformers': 'Transformers',
        'PIL': 'Pillow',
        'cv2': 'OpenCV',
    }
    
    missing = []
    for module, name in required.items():
        try:
            if module == 'PIL':
                import PIL
                version = PIL.__version__
            elif module == 'cv2':
                import cv2
                version = cv2.__version__
            else:
                mod = __import__(module)
                version = mod.__version__
            
            print(f"✅ {name}: {version}")
        except ImportError:
            print(f"❌ {name}: NOT INSTALLED")
            missing.append(name)
    
    if missing:
        print(f"\n⚠️  Missing packages: {', '.join(missing)}")
        print("Run: pip install -r requirements.txt")
        return False
    
    # Check CUDA
    try:
        import torch
        if torch.cuda.is_available():
            print(f"\n✅ CUDA available: {torch.cuda.get_device_name(0)}")
            print(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.1f} GB")
        else:
            print("\n⚠️  CUDA not available (will use CPU - slower)")
    except:
        pass
    
    return True

def configure_environment():
    """Configure optimal environment variables."""
    print_section("⚙️  ENVIRONMENT CONFIGURATION")
    
    configs = {
        'HF_HUB_DOWNLOAD_TIMEOUT': '600',  # 10 minute timeout
        'HF_HUB_ENABLE_HF_TRANSFER': '1',  # Fast transfer
        'TF_CPP_MIN_LOG_LEVEL': '3',  # Suppress TF warnings
    }
    
    for key, value in configs.items():
        os.environ[key] = value
        print(f"✅ Set {key}={value}")
    
    print("\n✅ Environment configured for optimal downloads")

def suggest_fixes(disk_ok, internet_ok, deps_ok, cached_models):
    """Suggest fixes based on diagnostics."""
    print_section("💡 RECOMMENDATIONS")
    
    if not disk_ok:
        print("🔴 CRITICAL: Free up disk space")
        print("   - Delete unnecessary files")
        print("   - Move files to external drive")
        print("   - Need at least 5GB free\n")
    
    if not internet_ok:
        print("🔴 CRITICAL: Fix internet connection")
        print("   - Check your network")
        print("   - Try VPN if HuggingFace is blocked")
        print("   - Wait if HF servers are down\n")
    
    if not deps_ok:
        print("🔴 CRITICAL: Install dependencies")
        print("   Run: pip install -r requirements.txt\n")
    
    if disk_ok and internet_ok and deps_ok:
        print("✅ All checks passed!")
        
        if cached_models:
            incomplete = [m for m in cached_models if not m['complete']]
            if incomplete:
                print("\n⚠️  Found incomplete downloads:")
                for m in incomplete:
                    print(f"   • {m['name']} ({m['size_mb']:.1f} MB)")
                print("\n   These will resume when you run the pipeline")
        
        print("\n🎯 Ready to run!")
        print("\nTry these commands:")
        print("  1. Quick test:")
        print("     python -c \"from simple_image_to_image import ImageToImagePipeline; print('OK')\"")
        print("\n  2. Run example:")
        print("     python examples.py 1")
        print("\n  3. Or use the pipeline directly")

def offer_cleanup():
    """Offer to clean incomplete downloads."""
    print_section("🧹 CLEANUP OPTIONS")
    
    cache_dir = Path.home() / ".cache" / "huggingface" / "hub"
    
    if not cache_dir.exists():
        print("No cache to clean")
        return
    
    cached_models = list(cache_dir.glob("models--*"))
    if not cached_models:
        print("No cached models to clean")
        return
    
    print(f"Found {len(cached_models)} cached model(s)")
    print("\nOptions:")
    print("  1. Keep all (resume downloads)")
    print("  2. Clear all (start fresh)")
    print("  3. Clear specific model")
    
    choice = input("\nChoice (1-3) or Enter to skip: ").strip()
    
    if choice == "2":
        confirm = input("⚠️  Clear ALL cached models? (yes/no): ").strip().lower()
        if confirm == "yes":
            shutil.rmtree(cache_dir)
            print("✅ Cache cleared")
        else:
            print("Cancelled")
    elif choice == "3":
        print("\nCached models:")
        for i, model in enumerate(cached_models, 1):
            name = model.name.replace("models--", "").replace("--", "/")
            print(f"  {i}. {name}")
        
        idx = input("\nModel number to clear: ").strip()
        try:
            idx = int(idx) - 1
            if 0 <= idx < len(cached_models):
                shutil.rmtree(cached_models[idx])
                print("✅ Model cache cleared")
            else:
                print("Invalid number")
        except:
            print("Cancelled")

def main():
    """Run all diagnostics."""
    print("\n" + "=" * 60)
    print("  🔍 IMAGE-TO-IMAGE PIPELINE DIAGNOSTIC")
    print("=" * 60)
    
    # Run checks
    disk_ok = check_disk_space()
    internet_ok = check_internet()
    cached_models = check_cache()
    deps_ok = check_dependencies()
    
    # Configure environment
    configure_environment()
    
    # Suggestions
    suggest_fixes(disk_ok, internet_ok, deps_ok, cached_models)
    
    # Cleanup option
    if cached_models:
        offer_cleanup()
    
    print("\n" + "=" * 60)
    print("  ✅ DIAGNOSTIC COMPLETE")
    print("=" * 60 + "\n")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nCancelled by user")
    except Exception as e:
        print(f"\n\n❌ Error running diagnostic: {e}")
        import traceback
        traceback.print_exc()
