"""
System requirement checks for PixelAI.
"""
import sys
import platform
import torch

def check_python_version():
    """Check if Python version meets requirements."""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8+ is required")
        print(f"   Current version: {version.major}.{version.minor}.{version.micro}")
        print("   Please upgrade Python from https://python.org")
        return False
    
    print(f"✅ Python {version.major}.{version.minor}.{version.micro} - OK")
    return True

def check_system_requirements():
    """Check system requirements and provide recommendations."""
    print("\n📋 System Requirements Check")
    print("-" * 30)
    
    try:
        import psutil
        
        # Memory check
        memory_gb = psutil.virtual_memory().total / (1024**3)
        print(f"💾 RAM: {memory_gb:.1f}GB")
        
        if memory_gb < 8:
            print("⚠️  Warning: Less than 8GB RAM detected")
            print("   Consider closing other applications for better performance")
        else:
            print("✅ RAM: Sufficient")
        
        # Disk space check
        disk_free = psutil.disk_usage('.').free / (1024**3)
        print(f"💽 Free disk space: {disk_free:.1f}GB")
        
        if disk_free < 10:
            print("⚠️  Warning: Less than 10GB free space")
            print("   AI models require significant storage space")
        else:
            print("✅ Disk space: Sufficient")
            
    except ImportError:
        print("ℹ️  Install psutil for detailed system info: pip install psutil")
    
    # GPU check
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name()
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"🎮 GPU: {gpu_name}")
        print(f"🔥 VRAM: {vram_gb:.1f}GB")
        
        if vram_gb < 6:
            print("⚠️  Warning: Less than 6GB VRAM")
            print("   Consider using smaller models or reducing batch size")
        else:
            print("✅ GPU: Excellent for AI generation")
    else:
        print("⚠️  No CUDA GPU detected - using CPU (slower)")
        print("   Consider using a NVIDIA GPU for better performance")

def get_device():
    """Get the appropriate torch device."""
    return "cuda" if torch.cuda.is_available() else "cpu"
