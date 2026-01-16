"""
Main entry point for PixelAI.
"""
import sys
import os
# Suppress Hugging Face and Windows-specific warnings
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

import shutil
import logging
from flask import Flask
from flask_cors import CORS
import warnings

# Suppress common warnings
warnings.filterwarnings("ignore", message=".*expandable_segments.*")

from .utils.system_check import check_python_version, check_system_requirements, get_device
from .utils.installer import install_dependencies
from .utils.config import LORAS_DIR, MODELS_DIR, CACHE_DIR
from .api.routes import api_bp, init_server

def setup_directories():
    """Create necessary directories."""
    for directory in [LORAS_DIR, MODELS_DIR, CACHE_DIR]:
        if not os.path.exists(directory):
            os.makedirs(directory)
            print(f"📁 Created: {directory}/")

def select_startup_model():
    """Interactive model selection."""
    print("\n📋 Base Model Selection")
    print("-" * 30)
    models = [
        {"name": "stabilityai/stable-diffusion-xl-base-1.0", "desc": "SDXL Base (Recommended)"},
        {"name": "runwayml/stable-diffusion-v1-5", "desc": "SD 1.5 - Faster/Smaller"},
        {"name": "none", "desc": "None (load manually later)"}
    ]
    
    for i, m in enumerate(models):
        print(f"  [{i+1}] {m['desc']}")
    
    while True:
        try:
            choice = input(f"\nEnter choice [1-{len(models)}] (default: 1): ").strip()
            idx = int(choice) - 1 if choice else 0
            if 0 <= idx < len(models):
                return models[idx]["name"]
        except ValueError:
            pass
        print("❌ Invalid choice.")

def run_server(chosen_model, offline_mode):
    """Initialize and run the Flask server."""
    app = Flask(__name__)
    CORS(app)
    
    # Suppress logging
    log = logging.getLogger('werkzeug')
    log.setLevel(logging.ERROR)
    
    # Global Hardware Acceleration Settings
    import torch
    if torch.cuda.is_available():
        # Utilize more GPU power
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        # Utilize all CPU cores for processing
        import psutil
        torch.set_num_threads(psutil.cpu_count(logical=True))
        print(f"⚡ CPU Optimization: Using {torch.get_num_threads()} threads")
    
    device = get_device()
    server = init_server(device=device, offline_mode=offline_mode)
    
    if chosen_model != "none":
        print(f"📦 Loading default model: {chosen_model}")
        server.sd_engine.load_model(chosen_model)
    
    app.register_blueprint(api_bp)
    
    print(f"\n✅ Server ready at http://127.0.0.1:5000")
    app.run(host='127.0.0.1', port=5000, debug=False, threaded=True, use_reloader=False)

def main():
    print("="*60)
    print("🎮 PIXEL AI BACKEND v2.0")
    print("="*60)
    
    if not check_python_version():
        sys.exit(1)
        
    check_system_requirements()
    
    if not install_dependencies():
        print("❌ Dependency installation failed.")
        sys.exit(1)
        
    setup_directories()
    
    chosen_model = select_startup_model()
    
    print("\nOffline Mode? [y/N]: ", end="")
    offline_mode = input().lower().strip() in ['y', 'yes']
    
    # Clean cache
    if os.path.exists("__pycache__"):
        try: shutil.rmtree("__pycache__")
        except: pass

    try:
        run_server(chosen_model, offline_mode)
    except KeyboardInterrupt:
        print("\n👋 Shutting down...")
    except Exception as e:
        import traceback
        traceback.print_exc()
        input("\nPress Enter to exit...")

if __name__ == "__main__":
    main()
