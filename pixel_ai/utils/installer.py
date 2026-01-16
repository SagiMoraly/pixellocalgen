"""
Dependency installer for PixelAI.
"""
import sys
import subprocess
import platform
import time

def install_dependencies():
    """Install required dependencies with progress indication."""
    print("\n📋 Installing Dependencies")
    print("-" * 30)
    
    # Check if dependencies are already installed
    print("🔍 Checking if dependencies are already installed...")
    try:
        import torch
        import diffusers
        import flask
        import peft
        import cv2
        print("✅ All dependencies already installed!")
        return True
    except ImportError as e:
        print(f"📦 Some dependencies missing: {e}")
        print("🔄 Installing required packages...")
    
    # Upgrade pip first
    print("📦 Upgrading pip...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "--upgrade", "pip"])
        print("✅ Pip upgraded")
    except subprocess.CalledProcessError:
        print("⚠️  Warning: Could not upgrade pip, continuing...")
    
    # Install PyTorch first (largest package)
    print("\n🔥 Installing PyTorch (this is the largest download)...")
    print("📥 This may take 5-10 minutes depending on your internet connection...")
    
    torch_installed = False
    
    # Try CUDA version first if available
    if platform.system() == "Windows":
        print("🎮 Trying PyTorch with CUDA support...")
        try:
            subprocess.check_call([
                sys.executable, "-m", "pip", "install", 
                "torch", "torchvision", "torchaudio",
                "--index-url", "https://download.pytorch.org/whl/cu121"
            ])
            print("✅ PyTorch with CUDA installed successfully")
            torch_installed = True
        except subprocess.CalledProcessError:
            print("⚠️  CUDA version failed, trying CPU version...")
    
    # Fallback to CPU version
    if not torch_installed:
        print("💻 Installing PyTorch CPU version...")
        try:
            subprocess.check_call([
                sys.executable, "-m", "pip", "install",
                "torch", "torchvision", "torchaudio",
                "--index-url", "https://download.pytorch.org/whl/cpu"
            ])
            print("✅ PyTorch CPU version installed successfully")
            torch_installed = True
        except subprocess.CalledProcessError as e:
            print(f"❌ Failed to install PyTorch: {e}")
            return False
    
    # Install other packages
    print("\n📚 Installing AI and web server libraries...")
    
    other_requirements = [
        "diffusers>=0.27.0", "transformers>=4.40.0", "accelerate>=0.29.0",
        "flask>=2.3.0", "flask-cors>=4.0.0", "pillow>=9.5.0",
        "numpy>=1.24.0", "safetensors>=0.4.0", "peft>=0.11.0",
        "opencv-python", "scipy", "timm", "einops", "kornia", "psutil"
    ]
    
    try:
        subprocess.check_call([
            sys.executable, "-m", "pip", "install"
        ] + other_requirements)
        print("✅ All other dependencies installed successfully")
    except subprocess.CalledProcessError as e:
        print(f"⚠️  Some packages failed, trying individual installation...")
        
        # Try installing packages individually
        failed_packages = []
        for package in other_requirements:
            try:
                print(f"📦 Installing {package}...")
                subprocess.check_call([
                    sys.executable, "-m", "pip", "install", package
                ])
                print(f"✅ {package} installed")
            except subprocess.CalledProcessError:
                print(f"❌ Failed to install {package}")
                failed_packages.append(package)
        
        if failed_packages:
            print(f"⚠️  Some packages failed: {failed_packages}")
            return False
    
    return True
