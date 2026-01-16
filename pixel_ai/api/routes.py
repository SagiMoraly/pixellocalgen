"""
Flask routes for PixelAI.
"""
import os
import io
import base64
from datetime import datetime
from flask import Blueprint, request, jsonify
from ..core.sd_engine import SDEngine
from ..core.segmentation import SegmentationEngine
from ..core.animation import AnimationEngine
from ..processing.pixel_art import process_for_pixel_art, process_animation_frames
from ..processing.spritesheet import create_sprite_sheet
from ..utils.config import DEFAULT_SETTINGS, LORA_COMPATIBILITY, ANIMATION_PRESETS, AVAILABLE_MODELS, LORAS_DIR

api_bp = Blueprint('api', __name__)

class AIServer:
    def __init__(self, device="cuda", offline_mode=False):
        self.sd_engine = SDEngine(device, offline_mode)
        self.segmentation_engine = SegmentationEngine(device, offline_mode)
        self.animation_engine = AnimationEngine(device, offline_mode)
        self.offline_mode = offline_mode
        self.device = device

server = None

def init_server(device="cuda", offline_mode=False):
    global server
    server = AIServer(device, offline_mode)
    return server

def image_to_base64(image):
    if image.mode != 'RGBA':
        image = image.convert('RGBA')
    return base64.b64encode(image.tobytes()).decode()

def frames_to_base64_list(frames):
    return [image_to_base64(f) for f in frames]

@api_bp.route('/generate', methods=['POST'])
def generate():
    try:
        data = request.get_json()
        prompt = data.get('prompt')
        if not prompt:
            return jsonify({"success": False, "error": "No prompt provided"}), 400
        
        kwargs = {
            "lora_model": data.get('lora_model'),
            "lora_strength": data.get('lora_strength', 1.0),
            "num_inference_steps": data.get('steps', DEFAULT_SETTINGS.get('num_inference_steps')),
            "guidance_scale": data.get('guidance_scale', DEFAULT_SETTINGS.get('guidance_scale')),
            "seed": data.get('seed', -1),
            "negative_prompt": data.get('negative_prompt', DEFAULT_SETTINGS.get('negative_prompt')),
            "width": data.get('width', 1024),
            "height": data.get('height', 1024)
        }
        
        start_time = datetime.now()
        image, used_seed = server.sd_engine.generate_image(prompt=prompt, **kwargs)
        
        if data.get('remove_background', False):
            image = server.segmentation_engine.remove_background(image)
        
        pixel_width = int(data.get('pixel_width', 64))
        pixel_height = int(data.get('pixel_height', 64))
        colors = int(data.get('colors', 16))
        
        pixel_image = process_for_pixel_art(
            image,
            target_size=(pixel_width, pixel_height),
            colors=colors
        )
        
        img_base64 = image_to_base64(pixel_image)
        generation_time = (datetime.now() - start_time).total_seconds()
        
        return jsonify({
            "success": True,
            "image": {
                "base64": img_base64,
                "width": pixel_width,
                "height": pixel_height,
                "mode": "rgba"
            },
            "seed": used_seed,
            "prompt": prompt,
            "generation_time": generation_time
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)}), 500

@api_bp.route('/health', methods=['GET'])
def health_check():
    return jsonify({
        "status": "healthy",
        "model_loaded": server.sd_engine.pipeline is not None,
        "animation_model_loaded": server.animation_engine.pipeline is not None,
        "current_model": server.sd_engine.current_model,
        "device": server.device,
        "version": "2.1.0",
        "features": ["generate", "animate", "background_removal"]
    })

@api_bp.route('/load_model', methods=['POST'])
def load_model_route():
    try:
        data = request.get_json()
        model_name = data.get('model_name')
        if not model_name:
            return jsonify({"success": False, "error": "No model_name provided"}), 400
        
        if server.sd_engine.load_model(model_name):
            return jsonify({
                "success": True,
                "model": model_name,
                "device": server.device
            })
        else:
            return jsonify({"success": False, "error": f"Failed to load {model_name}"}), 500
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@api_bp.route('/models', methods=['GET'])
def list_models():
    return jsonify({"models": AVAILABLE_MODELS})

@api_bp.route('/loras', methods=['GET'])
def list_loras():
    current_model = server.sd_engine.current_model
    if current_model and "xl" in current_model.lower():
        lora_models = list(LORA_COMPATIBILITY["sdxl"])
    elif current_model and "v1" in current_model.lower():
        lora_models = list(LORA_COMPATIBILITY["sd15"])
    else:
        lora_models = list(LORA_COMPATIBILITY["sdxl"])
    
    if not os.path.exists(LORAS_DIR):
        os.makedirs(LORAS_DIR)
    
    for filename in os.listdir(LORAS_DIR):
        if filename.endswith(".safetensors"):
            lora_path = os.path.join(LORAS_DIR, filename).replace("\\", "/")
            if lora_path not in lora_models:
                lora_models.append(lora_path)
    
    return jsonify({"loras": lora_models})

@api_bp.route('/animate', methods=['POST'])
def animate():
    try:
        data = request.get_json()
        prompt = data.get('prompt')
        if not prompt:
            return jsonify({"success": False, "error": "No prompt provided"}), 400
        
        animation_type = data.get('animation_type', 'idle')
        frame_count = data.get('frame_count')
        motion_scale = data.get('motion_scale')
        
        kwargs = {
            "lora_model": data.get('lora_model'),
            "lora_strength": data.get('lora_strength', 1.0),
            "num_inference_steps": data.get('steps', 25),
            "guidance_scale": data.get('guidance_scale', 7.5),
            "seed": data.get('seed', -1),
            "negative_prompt": data.get('negative_prompt', DEFAULT_SETTINGS.get('negative_prompt'))
        }
        
        pixel_width = int(data.get('pixel_width', 64))
        pixel_height = int(data.get('pixel_height', 64))
        colors = int(data.get('colors', 16))
        remove_background = data.get('remove_background', False)
        output_format = data.get('output_format', 'frames')
        spritesheet_columns = data.get('spritesheet_columns')
        
        start_time = datetime.now()
        
        frames, used_seed = server.animation_engine.generate_animation(
            prompt=prompt,
            animation_type=animation_type,
            frame_count=frame_count,
            motion_scale=motion_scale,
            **kwargs
        )
        
        processed_frames = process_animation_frames(
            frames,
            target_size=(pixel_width, pixel_height),
            colors=colors,
            remove_bg_fn=server.segmentation_engine.remove_background if remove_background else None
        )
        
        generation_time = (datetime.now() - start_time).total_seconds()
        
        if output_format == 'spritesheet':
            sprite_sheet, sheet_info = create_sprite_sheet(processed_frames, columns=spritesheet_columns)
            img_base64 = image_to_base64(sprite_sheet)
            
            return jsonify({
                "success": True,
                "spritesheet": {
                    "base64": img_base64,
                    "width": sprite_sheet.width,
                    "height": sprite_sheet.height,
                    "mode": "rgba",
                    "columns": sheet_info["columns"],
                    "rows": sheet_info["rows"],
                    "frame_width": sheet_info["frame_width"],
                    "frame_height": sheet_info["frame_height"]
                },
                "frame_count": len(processed_frames),
                "animation_type": animation_type,
                "seed": used_seed,
                "prompt": prompt,
                "generation_time": generation_time
            })
        else:
            base64_frames = frames_to_base64_list(processed_frames)
            return jsonify({
                "success": True,
                "frames": [{
                    "base64": b64,
                    "width": pixel_width,
                    "height": pixel_height,
                    "mode": "rgba",
                    "index": i
                } for i, b64 in enumerate(base64_frames)],
                "frame_count": len(processed_frames),
                "animation_type": animation_type,
                "seed": used_seed,
                "prompt": prompt,
                "generation_time": generation_time
            })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e)}), 500

@api_bp.route('/animation_presets', methods=['GET'])
def list_animation_presets():
    presets = {name: {
        "frames": p["frames"],
        "motion_scale": p["motion_scale"],
        "description": p["description"]
    } for name, p in ANIMATION_PRESETS.items()}
    return jsonify({"presets": presets})

@api_bp.route('/load_animation_model', methods=['POST'])
def load_animation_model_route():
    try:
        data = request.get_json() or {}
        base_model = data.get('base_model', 'runwayml/stable-diffusion-v1-5')
        if server.animation_engine.load_model(base_model):
            return jsonify({
                "success": True,
                "message": "AnimateDiff model loaded successfully",
                "device": server.device
            })
        else:
            return jsonify({"success": False, "error": "Failed to load AnimateDiff model"}), 500
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500
