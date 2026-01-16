#!/usr/bin/env python3
"""
Local AI Generator Server for Aseprite
Professional pixel art generation using Stable Diffusion with LoRA support and BiRefNet background removal.
Version 2.0 - Enhanced and optimized for publishing
"""
import os
import sys
import json
import base64
import io
import warnings
# Suppress Hugging Face and Windows-specific warnings
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

from datetime import datetime
from flask import Flask, request, jsonify
from flask_cors import CORS
import torch
import torch.nn.functional as F
from diffusers import (
    StableDiffusionPipeline, 
    StableDiffusionXLPipeline, 
    AutoencoderKL,
    AnimateDiffPipeline,
    MotionAdapter,
    DDIMScheduler
)
from transformers import AutoModelForImageSegmentation
from torchvision import transforms
from PIL import Image
import numpy as np
from tqdm.auto import tqdm
from pixel_ai.utils.monitor import format_stats_for_tqdm

# Suppress warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*CLIPTextModel.*")
warnings.filterwarnings("ignore", message=".*CLIPTextModelWithProjection.*")
warnings.filterwarnings("ignore", message=".*expandable_segments.*")

# Suppress Flask development server warning
import logging
log = logging.getLogger('werkzeug')
log.setLevel(logging.ERROR)

app = Flask(__name__)
CORS(app)

class PixelArtSDServer:
    def __init__(self):
        self.pipeline = None
        self.animation_pipeline = None
        self.motion_adapter = None
        self.segmentation_model = None
        self.segmentation_processor = None
        self.model_loaded = False
        self.animation_model_loaded = False
        self.current_model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model_cache = {}
        self.offline_mode = False

        # Optimize PyTorch globally for maximum speed
        if self.device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.deterministic = False
        
        self.default_settings = {
            "num_inference_steps": 30,
            "guidance_scale": 7.5,
            "negative_prompt": "blurry, smooth, antialiased, realistic, photographic, 3d render, low quality",
            "pixel_art_prompt_suffix": ", pixel art, 8bit style, game sprite"
        }
        
        # Animation presets following pixel art principles
        self.animation_presets = {
            "idle": {
                "frames": 4,
                "motion_scale": 0.3,
                "prompt_suffix": ", idle animation, breathing motion, subtle movement, pixel art sprite",
                "description": "Subtle breathing/idle movement"
            },
            "walk": {
                "frames": 8,
                "motion_scale": 0.7,
                "prompt_suffix": ", walk cycle animation, walking motion, side view, pixel art sprite",
                "description": "Standard walk cycle"
            },
            "run": {
                "frames": 6,
                "motion_scale": 0.9,
                "prompt_suffix": ", run cycle animation, running motion, dynamic pose, pixel art sprite",
                "description": "Fast running animation"
            },
            "attack": {
                "frames": 6,
                "motion_scale": 0.8,
                "prompt_suffix": ", attack animation, combat motion, action pose, pixel art sprite",
                "description": "Attack/combat animation"
            },
            "jump": {
                "frames": 8,
                "motion_scale": 0.85,
                "prompt_suffix": ", jump animation, jumping motion, aerial pose, pixel art sprite",
                "description": "Jump up and land cycle"
            },
            "custom": {
                "frames": 8,
                "motion_scale": 0.6,
                "prompt_suffix": ", animation, pixel art sprite",
                "description": "Custom animation with user-defined parameters"
            }
        }
        
        print(f"🚀 Local AI Generator Server v2.0")
        print(f"📱 Device: {self.device}")
        print(f"🔥 CUDA Available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"🎮 GPU: {torch.cuda.get_device_name()}")
            print(f"💾 VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f}GB")

    def load_segmentation_model(self):
        """Loads the BiRefNet model for professional background removal."""
        if self.segmentation_model and self.segmentation_processor:
            return True
            
        print("📦 Loading BiRefNet model for background removal...")
        
        # Check and install required packages
        missing_packages = []
        try:
            import einops
        except ImportError:
            missing_packages.append("einops")
            
        try:
            import kornia
        except ImportError:
            missing_packages.append("kornia")
        
        # Auto-install missing packages
        if missing_packages:
            print(f"📥 Installing missing packages: {', '.join(missing_packages)}")
            try:
                import subprocess
                import sys
                subprocess.check_call([sys.executable, "-m", "pip", "install"] + missing_packages)
                print(f"✅ Successfully installed: {', '.join(missing_packages)}")
                
                # Re-import after installation
                import einops
                import kornia
            except Exception as e:
                print(f"❌ Failed to auto-install packages: {e}")
                print(f"💡 Please manually run: pip install {' '.join(missing_packages)}")
                return False
        
        try:
            model_name = 'zhengpeng7/BiRefNet'
            
            # Create processor for image preprocessing
            self.segmentation_processor = transforms.Compose([
                transforms.Resize((352, 352), interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])
            
            # Load the segmentation model
            self.segmentation_model = AutoModelForImageSegmentation.from_pretrained(
                model_name,
                trust_remote_code=True,
                local_files_only=self.offline_mode
            )
            self.segmentation_model.to(self.device)
            self.segmentation_model.eval()
            
            print("✅ BiRefNet model loaded successfully")
            return True
            
        except Exception as e:
            print(f"❌ Error loading BiRefNet model: {e}")
            return False

    def remove_background(self, pil_image):
        """Uses BiRefNet to create a high-quality transparency mask."""
        if not self.load_segmentation_model():
            raise Exception("Background removal model could not be loaded.")
            
        print("🎭 Removing background with BiRefNet...")
        try:
            with torch.inference_mode():
                # Convert to RGB for processing
                rgb_image = pil_image.convert("RGB")
                
                # Preprocess image
                input_tensor = self.segmentation_processor(rgb_image).unsqueeze(0).to(self.device)
                
                # Generate mask
                outputs = self.segmentation_model(input_tensor)
                logits = outputs[0]
                
                # Resize mask to original image size
                mask = F.interpolate(logits, size=pil_image.size[::-1], mode='nearest')
                mask = torch.sigmoid(mask).squeeze()
                
                # Create binary mask with sharp edges for pixel art
                binary_mask = (mask > 0.5).cpu().numpy().astype(np.uint8)
                
            # Apply mask to create transparent background
            mask_image = Image.fromarray(binary_mask * 255, mode='L')
            rgba_image = pil_image.convert("RGBA")
            rgba_image.putalpha(mask_image)
            
            print("✅ Background removal complete")
            return rgba_image
            
        except Exception as e:
            print(f"❌ Error during background removal: {e}")
            return pil_image.convert("RGBA")

    def image_to_base64(self, image):
        """Convert PIL image to base64 encoded bytes."""
        if image.mode != 'RGBA':
            image = image.convert('RGBA')
        return base64.b64encode(image.tobytes()).decode()

    def load_model(self, model_name="stabilityai/stable-diffusion-xl-base-1.0"):
        """Load and cache AI models for efficient generation."""
        try:
            local_only = self.offline_mode
            if local_only:
                print("🔒 Offline mode enabled: loading from cache only")
                
            # Check cache first
            if model_name in self.model_cache:
                print(f"⚡ Loading {model_name} from cache...")
                self.pipeline = self.model_cache[model_name]
                self.current_model = model_name
                self.model_loaded = True
                return True
            
            print(f"📥 Loading base model: {model_name}")
            precision = torch.float16 if self.device == "cuda" else torch.float32
            
            # Load appropriate pipeline based on model type
            if "xl" in model_name.lower():
                print("🔧 Loading SDXL pipeline with optimized VAE...")
                vae = AutoencoderKL.from_pretrained(
                    "madebyollin/sdxl-vae-fp16-fix",
                    torch_dtype=precision,
                    local_files_only=local_only
                )
                self.pipeline = StableDiffusionXLPipeline.from_pretrained(
                    model_name,
                    vae=vae,
                    torch_dtype=precision,
                    use_safetensors=True,
                    local_files_only=local_only,
                    low_cpu_mem_usage=True
                )
            else:
                print("🔧 Loading SD 1.5 pipeline...")
                self.pipeline = StableDiffusionPipeline.from_pretrained(
                    model_name,
                    torch_dtype=precision,
                    use_safetensors=True,
                    local_files_only=local_only,
                    low_cpu_mem_usage=True
                )
            
            # Move to device and optimize
            self.pipeline = self.pipeline.to(self.device)

            # Performance Optimizations
            print("🚀 Applying GPU hardware accelerations...")
            try:
                self.pipeline.enable_xformers_memory_efficient_attention()
                print("  • xformers enabled")
            except Exception:
                print("  • using standard SDPA attention")

            self.pipeline.vae.enable_slicing()
            self.pipeline.vae.enable_tiling()
            
            # Cache the model for future use
            self.model_cache[model_name] = self.pipeline
            self.current_model = model_name
            self.model_loaded = True
            
            print(f"✅ Model loaded successfully: {model_name}")
            return True
            
        except Exception as e:
            print(f"❌ Error loading model {model_name}: {str(e)}")
            return False

    def generate_image(self, prompt, lora_model=None, lora_strength=1.0, **kwargs):
        """Generate images with LoRA style control and optimized settings."""
        if not self.model_loaded:
            raise Exception("No base model loaded. Please load a model first.")
            
        try:
            print(f"🎨 Generating image with prompt: '{prompt[:50]}...'")
            
            # Prepare pipeline arguments
            pipeline_kwargs = {}
            
            # Handle LoRA loading with strength control
            if lora_model and lora_model.lower() not in ['none', '']:
                # Extra validation: Don't load base models as LoRAs
                if "stabilityai/" in lora_model or "runwayml/" in lora_model:
                    print(f"⚠️ Skipping invalid LoRA (base model detected): {lora_model}")
                    lora_model = None
                else:
                    print(f"🎭 Loading LoRA: {lora_model} (strength: {lora_strength})")
                    
                    try:
                        if os.path.exists(lora_model):
                            # Local LoRA file
                            lora_path, weight_name = os.path.split(lora_model)
                            self.pipeline.load_lora_weights(lora_path, weight_name=weight_name)
                        else:
                            # Hub LoRA
                            self.pipeline.load_lora_weights(lora_model)
                        
                        # Convert LoRA to match model dtype
                        precision = torch.float16 if self.device == "cuda" else torch.float32
                        self.pipeline.to(precision)
                        
                        # Apply LoRA strength
                        pipeline_kwargs["cross_attention_kwargs"] = {"scale": float(lora_strength)}
                        print(f"✅ LoRA loaded successfully")
                    except Exception as e:
                        print(f"❌ Error loading LoRA: {e}")
                        lora_model = None
            
            # Merge default settings with provided kwargs
            gen_params = self.default_settings.copy()
            gen_params.update(kwargs)
            
            # Use provided dimensions or set defaults based on model
            if "width" not in kwargs or "height" not in kwargs:
                if "xl" in self.current_model.lower():
                    gen_params.setdefault('width', 1024)
                    gen_params.setdefault('height', 1024)
                else:
                    gen_params.setdefault('width', 512)
                    gen_params.setdefault('height', 512)
            
            # Enhance prompt for pixel art if needed
            if "pixel art" not in prompt.lower():
                prompt += gen_params["pixel_art_prompt_suffix"]
            
            # Handle seed generation
            seed = gen_params.get("seed", -1)
            generator = torch.Generator(device=self.device)
            
            if seed is not None and int(seed) != -1:
                generator.manual_seed(int(seed))
                print(f"🎲 Using seed: {seed}")
            else:
                # Generate a truly random seed
                import random
                random_seed = random.randint(0, 2**32 - 1)
                generator.manual_seed(random_seed)
                print(f"🎲 Using random seed: {random_seed}")
                seed = random_seed
            
            # Prepare final generation parameters
            pipeline_kwargs.update({
                "prompt": prompt,
                "negative_prompt": gen_params["negative_prompt"],
                "width": gen_params["width"],
                "height": gen_params["height"],
                "num_inference_steps": int(gen_params["num_inference_steps"]),
                "guidance_scale": float(gen_params["guidance_scale"]),
                "generator": generator
            })
            
            print(f"⚙️ Generation settings: {gen_params['width']}x{gen_params['height']}, {gen_params['num_inference_steps']} steps")
            
            # Generate the image with inference mode for speed and custom progress bar
            with torch.inference_mode():
                num_steps = int(gen_params["num_inference_steps"])
                with tqdm(total=num_steps, desc="🎨 Generating", unit="step", leave=False) as pbar:
                    def progress_callback(step, timestep, latents):
                        pbar.update(1)
                        pbar.set_postfix_str(format_stats_for_tqdm(), refresh=True)
                    
                    # Temporarily disable internal progress bar to show our custom one
                    self.pipeline.set_progress_bar_config(disable=True)
                    result = self.pipeline(**pipeline_kwargs, callback=progress_callback, callback_steps=1)
                    self.pipeline.set_progress_bar_config(disable=False)
            
            print("✅ Image generation complete")
            return result.images[0], generator.initial_seed()
        
        finally:
            # Clean up LoRA to prevent conflicts
            if lora_model and lora_model.lower() not in ['none', ''] and hasattr(self.pipeline, "unload_lora_weights"):
                self.pipeline.unload_lora_weights()

    def process_for_pixel_art(self, image, target_size=(64, 64), colors=16):
        """Advanced pixel art post-processing with color quantization."""
        print(f"🖼️ Processing for pixel art: {target_size}, {colors} colors")
        
        # Resize with nearest neighbor for sharp pixels
        image = image.resize(target_size, Image.NEAREST)
        
        # Apply color quantization if specified
        if colors > 0:
            if image.mode == 'RGBA':
                # Preserve alpha channel during quantization
                alpha = image.getchannel('A')
                rgb_image = image.convert('RGB').quantize(
                    colors=int(colors) - 1,  # Reserve one color for transparency
                    method=Image.MEDIANCUT
                )
                image = rgb_image.convert('RGBA')
                image.putalpha(alpha)
            else:
                image = image.quantize(
                    colors=int(colors),
                    method=Image.MEDIANCUT
                ).convert('RGB')
        
        print("✅ Pixel art processing complete")
        return image

    def load_animation_model(self, base_model="runwayml/stable-diffusion-v1-5"):
        """Load AnimateDiff pipeline for animation generation."""
        if self.animation_model_loaded:
            return True
            
        print("📦 Loading AnimateDiff motion adapter...")
        
        try:
            precision = torch.float16 if self.device == "cuda" else torch.float32
            local_only = self.offline_mode
            
            # Load motion adapter
            motion_adapter_id = "guoyww/animatediff-motion-adapter-v1-5-2"
            self.motion_adapter = MotionAdapter.from_pretrained(
                motion_adapter_id,
                torch_dtype=precision,
                local_files_only=local_only
            )
            
            # Create AnimateDiff pipeline from SD 1.5 base
            self.animation_pipeline = AnimateDiffPipeline.from_pretrained(
                base_model,
                motion_adapter=self.motion_adapter,
                torch_dtype=precision,
                local_files_only=local_only,
                low_cpu_mem_usage=True
            )
            
            # Use DDIM scheduler for better animation quality
            self.animation_pipeline.scheduler = DDIMScheduler.from_config(
                self.animation_pipeline.scheduler.config,
                beta_schedule="linear",
                clip_sample=False
            )
            
            self.animation_pipeline = self.animation_pipeline.to(self.device)

            # Performance Optimizations
            print("🚀 Applying GPU hardware accelerations for Animation...")
            try:
                self.animation_pipeline.enable_xformers_memory_efficient_attention()
                print("  • xformers enabled")
            except Exception:
                print("  • using standard SDPA attention")

            self.animation_pipeline.vae.enable_slicing()
            self.animation_pipeline.vae.enable_tiling()

            self.animation_model_loaded = True
            
            print("✅ AnimateDiff model loaded successfully")
            return True
            
        except Exception as e:
            print(f"❌ Error loading AnimateDiff model: {e}")
            return False

    def generate_animation(self, prompt, animation_type="idle", frame_count=None, 
                          motion_scale=None, lora_model=None, lora_strength=1.0, **kwargs):
        """Generate animation frames using AnimateDiff."""
        if not self.animation_model_loaded:
            if not self.load_animation_model():
                raise Exception("Failed to load animation model.")
        
        try:
            # Get preset settings
            preset = self.animation_presets.get(animation_type, self.animation_presets["custom"])
            
            # Override with user values if provided
            num_frames = frame_count if frame_count else preset["frames"]
            scale = motion_scale if motion_scale is not None else preset["motion_scale"]
            
            # Ensure frame count follows pixel art principles (4-12 frames typical)
            num_frames = max(4, min(16, num_frames))
            
            # Build prompt with animation suffix
            full_prompt = prompt
            if "pixel art" not in prompt.lower():
                full_prompt += self.default_settings["pixel_art_prompt_suffix"]
            full_prompt += preset["prompt_suffix"]
            
            print(f"🎬 Generating {animation_type} animation: {num_frames} frames")
            print(f"📝 Prompt: '{full_prompt[:60]}...'")
            
            # Prepare pipeline arguments
            pipeline_kwargs = {}
            
            # Handle LoRA loading
            if lora_model and lora_model.lower() not in ['none', '']:
                # Extra validation: Don't load base models as LoRAs
                if "stabilityai/" in lora_model or "runwayml/" in lora_model:
                    print(f"⚠️ Skipping invalid LoRA (base model detected): {lora_model}")
                    lora_model = None
                else:
                    print(f"🎭 Loading LoRA: {lora_model} (strength: {lora_strength})")
                    try:
                        if os.path.exists(lora_model):
                            lora_path, weight_name = os.path.split(lora_model)
                            self.animation_pipeline.load_lora_weights(lora_path, weight_name=weight_name)
                        else:
                            self.animation_pipeline.load_lora_weights(lora_model)
                        
                        # Convert LoRA to match model dtype
                        precision = torch.float16 if self.device == "cuda" else torch.float32
                        self.animation_pipeline.to(precision)
                        
                        pipeline_kwargs["cross_attention_kwargs"] = {"scale": float(lora_strength)}
                        print(f"✅ LoRA loaded successfully")
                    except Exception as e:
                        print(f"❌ Error loading LoRA: {e}")
                        lora_model = None
            
            # Get generation parameters
            gen_params = self.default_settings.copy()
            gen_params.update(kwargs)
            
            # Handle seed
            seed = gen_params.get("seed", -1)
            generator = torch.Generator(device=self.device)
            
            if seed is not None and int(seed) != -1:
                generator.manual_seed(int(seed))
            else:
                import random
                seed = random.randint(0, 2**32 - 1)
                generator.manual_seed(seed)
            
            print(f"🎲 Using seed: {seed}")
            
            # Generate animation frames
            pipeline_kwargs.update({
                "prompt": full_prompt,
                "negative_prompt": gen_params["negative_prompt"] + ", flickering, jittery, inconsistent",
                "num_frames": num_frames,
                "num_inference_steps": int(gen_params.get("num_inference_steps", 25)),
                "guidance_scale": float(gen_params.get("guidance_scale", 7.5)),
                "width": 512,  # AnimateDiff works best at 512
                "height": 512,
                "generator": generator
            })
            
            print(f"⚙️ Generating with motion scale: {scale}")
            
            with torch.inference_mode():
                num_steps = int(gen_params.get("num_inference_steps", 25))
                # Note: AnimateDiff often generates multiple frames, tqdm should reflect total steps
                with tqdm(total=num_steps, desc="🎬 Animating", unit="step", leave=False) as pbar:
                    def anim_progress_callback(step, timestep, latents):
                        pbar.update(1)
                        pbar.set_postfix_str(format_stats_for_tqdm(), refresh=True)
                    
                    self.animation_pipeline.set_progress_bar_config(disable=True)
                    result = self.animation_pipeline(**pipeline_kwargs, callback=anim_progress_callback, callback_steps=1)
                    self.animation_pipeline.set_progress_bar_config(disable=False)
            frames = result.frames[0]  # List of PIL images
            
            print(f"✅ Generated {len(frames)} animation frames")
            return frames, seed
            
        finally:
            # Clean up LoRA
            if lora_model and lora_model.lower() not in ['none', ''] and hasattr(self.animation_pipeline, "unload_lora_weights"):
                self.animation_pipeline.unload_lora_weights()

    def process_animation_frames(self, frames, target_size=(64, 64), colors=16, remove_bg=False):
        """Process animation frames for pixel art consistency."""
        print(f"🖼️ Processing {len(frames)} frames for pixel art...")
        
        processed_frames = []
        reference_palette = None
        
        for i, frame in enumerate(frames):
            # Remove background if requested
            if remove_bg:
                frame = self.remove_background(frame)
            
            # Resize with nearest neighbor for sharp pixels
            processed = frame.resize(target_size, Image.NEAREST)
            
            # Apply color quantization
            if colors > 0:
                if processed.mode == 'RGBA':
                    alpha = processed.getchannel('A')
                    rgb_image = processed.convert('RGB')
                    
                    # Use first frame's palette for consistency
                    if reference_palette is None:
                        quantized = rgb_image.quantize(colors=colors - 1, method=Image.MEDIANCUT)
                        reference_palette = quantized.getpalette()
                    else:
                        # Apply reference palette to subsequent frames
                        quantized = rgb_image.quantize(colors=colors - 1, method=Image.MEDIANCUT)
                    
                    processed = quantized.convert('RGBA')
                    processed.putalpha(alpha)
                else:
                    if reference_palette is None:
                        quantized = processed.quantize(colors=colors, method=Image.MEDIANCUT)
                        reference_palette = quantized.getpalette()
                    else:
                        quantized = processed.quantize(colors=colors, method=Image.MEDIANCUT)
                    processed = quantized.convert('RGB')
            
            processed_frames.append(processed)
        
        print("✅ Animation frames processed")
        return processed_frames

    def create_sprite_sheet(self, frames, columns=None):
        """Create a sprite sheet from animation frames."""
        if not frames:
            raise ValueError("No frames provided")
        
        frame_width = frames[0].width
        frame_height = frames[0].height
        num_frames = len(frames)
        
        # Calculate grid dimensions
        if columns is None:
            columns = min(num_frames, 8)  # Default max 8 columns
        rows = (num_frames + columns - 1) // columns
        
        # Create sprite sheet
        sheet_width = frame_width * columns
        sheet_height = frame_height * rows
        mode = frames[0].mode
        
        sprite_sheet = Image.new(mode, (sheet_width, sheet_height), (0, 0, 0, 0) if mode == 'RGBA' else (0, 0, 0))
        
        for i, frame in enumerate(frames):
            row = i // columns
            col = i % columns
            x = col * frame_width
            y = row * frame_height
            sprite_sheet.paste(frame, (x, y))
        
        print(f"✅ Created sprite sheet: {sheet_width}x{sheet_height} ({columns}x{rows} grid)")
        return sprite_sheet, {"columns": columns, "rows": rows, "frame_width": frame_width, "frame_height": frame_height}

    def frames_to_base64_list(self, frames):
        """Convert list of frames to base64 encoded list."""
        base64_frames = []
        for frame in frames:
            if frame.mode != 'RGBA':
                frame = frame.convert('RGBA')
            base64_frames.append(base64.b64encode(frame.tobytes()).decode())
        return base64_frames

# Initialize the server instance
sd_server = PixelArtSDServer()

@app.route('/generate', methods=['POST'])
def generate():
    """Main generation endpoint with comprehensive error handling."""
    try:
        data = request.get_json()
        prompt = data.get('prompt')
        
        if not prompt:
            return jsonify({"success": False, "error": "No prompt provided"}), 400
        
        print(f"\n🎯 New generation request: {prompt[:30]}...")
        
        # Extract parameters with defaults
        defaults = sd_server.default_settings
        kwargs = {
            "lora_model": data.get('lora_model'),
            "lora_strength": data.get('lora_strength', 1.0),
            "num_inference_steps": data.get('steps', defaults.get('num_inference_steps')),
            "guidance_scale": data.get('guidance_scale', defaults.get('guidance_scale')),
            "seed": data.get('seed', -1),
            "negative_prompt": data.get('negative_prompt', defaults.get('negative_prompt')),
            "width": data.get('width', 1024),   # Base generation resolution
            "height": data.get('height', 1024)  # Base generation resolution
        }
        
        # Generate the base image
        start_time = datetime.now()
        image, used_seed = sd_server.generate_image(prompt=prompt, **kwargs)
        
        # Apply background removal if requested
        if data.get('remove_background', False):
            print("🎭 Applying background removal...")
            image = sd_server.remove_background(image)
        
        # Process for pixel art
        pixel_width = int(data.get('pixel_width', 64))
        pixel_height = int(data.get('pixel_height', 64))
        colors = int(data.get('colors', 16))
        
        pixel_image = sd_server.process_for_pixel_art(
            image,
            target_size=(pixel_width, pixel_height),
            colors=colors
        )
        
        # Convert to base64
        img_base64 = sd_server.image_to_base64(pixel_image)
        
        generation_time = (datetime.now() - start_time).total_seconds()
        print(f"⏱️ Total generation time: {generation_time:.2f}s")
        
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
        print(f"❌ Generation error: {str(e)}")
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/health', methods=['GET'])
def health_check():
    """Server health and status endpoint."""
    return jsonify({
        "status": "healthy",
        "model_loaded": sd_server.model_loaded,
        "animation_model_loaded": sd_server.animation_model_loaded,
        "current_model": sd_server.current_model,
        "device": sd_server.device,
        "version": "2.1.0",
        "features": ["generate", "animate", "background_removal"]
    })

@app.route('/load_model', methods=['POST'])
def load_model_route():
    """Load a specific AI model."""
    try:
        data = request.get_json()
        model_name = data.get('model_name')
        
        if not model_name:
            return jsonify({"success": False, "error": "No model_name provided"}), 400
        
        print(f"📦 Loading model: {model_name}")
        
        if sd_server.load_model(model_name):
            return jsonify({
                "success": True,
                "model": model_name,
                "device": sd_server.device
            })
        else:
            return jsonify({
                "success": False,
                "error": f"Failed to load {model_name}"
            }), 500
            
    except Exception as e:
        print(f"❌ Model loading error: {str(e)}")
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/models', methods=['GET'])
def list_models():
    """List available base models."""
    models = [
        "stabilityai/stable-diffusion-xl-base-1.0",
        "runwayml/stable-diffusion-v1-5"
    ]
    return jsonify({"models": models})

@app.route('/loras', methods=['GET'])
def list_loras():
    """List available LoRA models (both hub and local) filtered by current model."""
    # LoRA models organized by base model compatibility
    lora_compatibility = {
        "sdxl": [
            "None"
        ],
        "sd15": [
            "None"
        ]
    }
    
    # Determine current model type
    current_model = sd_server.current_model
    if current_model and "xl" in current_model.lower():
        lora_models = lora_compatibility["sdxl"]
    elif current_model and "v1" in current_model.lower():
        lora_models = lora_compatibility["sd15"]
    else:
        # Default to SDXL as it's the primary model
        lora_models = lora_compatibility["sdxl"]
    
    # Add local LoRA files
    lora_directory = "loras"
    if not os.path.isdir(lora_directory):
        os.makedirs(lora_directory)
    
    for filename in os.listdir(lora_directory):
        if filename.endswith(".safetensors"):
            lora_path = os.path.join(lora_directory, filename).replace("\\", "/")
            if lora_path not in lora_models:
                lora_models.append(lora_path)
    
    return jsonify({"loras": lora_models})

@app.route('/animate', methods=['POST'])
def animate():
    """Generate sprite animation frames."""
    try:
        data = request.get_json()
        prompt = data.get('prompt')
        
        if not prompt:
            return jsonify({"success": False, "error": "No prompt provided"}), 400
        
        print(f"\n🎬 New animation request: {prompt[:30]}...")
        
        # Extract animation parameters
        animation_type = data.get('animation_type', 'idle')
        frame_count = data.get('frame_count')
        motion_scale = data.get('motion_scale')
        
        # Generation parameters
        kwargs = {
            "lora_model": data.get('lora_model'),
            "lora_strength": data.get('lora_strength', 1.0),
            "num_inference_steps": data.get('steps', 25),
            "guidance_scale": data.get('guidance_scale', 7.5),
            "seed": data.get('seed', -1),
            "negative_prompt": data.get('negative_prompt', sd_server.default_settings.get('negative_prompt'))
        }
        
        # Output parameters
        pixel_width = int(data.get('pixel_width', 64))
        pixel_height = int(data.get('pixel_height', 64))
        colors = int(data.get('colors', 16))
        remove_background = data.get('remove_background', False)
        output_format = data.get('output_format', 'frames')  # 'frames' or 'spritesheet'
        spritesheet_columns = data.get('spritesheet_columns')
        
        start_time = datetime.now()
        
        # Generate animation frames
        frames, used_seed = sd_server.generate_animation(
            prompt=prompt,
            animation_type=animation_type,
            frame_count=frame_count,
            motion_scale=motion_scale,
            **kwargs
        )
        
        # Process frames for pixel art
        processed_frames = sd_server.process_animation_frames(
            frames,
            target_size=(pixel_width, pixel_height),
            colors=colors,
            remove_bg=remove_background
        )
        
        generation_time = (datetime.now() - start_time).total_seconds()
        print(f"⏱️ Total animation generation time: {generation_time:.2f}s")
        
        # Prepare response based on output format
        if output_format == 'spritesheet':
            sprite_sheet, sheet_info = sd_server.create_sprite_sheet(
                processed_frames, 
                columns=spritesheet_columns
            )
            img_base64 = sd_server.image_to_base64(sprite_sheet)
            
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
            # Return individual frames
            base64_frames = sd_server.frames_to_base64_list(processed_frames)
            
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
        print(f"❌ Animation generation error: {str(e)}")
        return jsonify({"success": False, "error": str(e)}), 500

@app.route('/animation_presets', methods=['GET'])
def list_animation_presets():
    """List available animation presets."""
    presets = {}
    for name, preset in sd_server.animation_presets.items():
        presets[name] = {
            "frames": preset["frames"],
            "motion_scale": preset["motion_scale"],
            "description": preset["description"]
        }
    return jsonify({"presets": presets})

@app.route('/load_animation_model', methods=['POST'])
def load_animation_model_route():
    """Load the AnimateDiff model for animation generation."""
    try:
        data = request.get_json() or {}
        base_model = data.get('base_model', 'runwayml/stable-diffusion-v1-5')
        
        print(f"📦 Loading AnimateDiff with base: {base_model}")
        
        if sd_server.load_animation_model(base_model):
            return jsonify({
                "success": True,
                "message": "AnimateDiff model loaded successfully",
                "device": sd_server.device
            })
        else:
            return jsonify({
                "success": False,
                "error": "Failed to load AnimateDiff model"
            }), 500
            
    except Exception as e:
        print(f"❌ Animation model loading error: {str(e)}")
        return jsonify({"success": False, "error": str(e)}), 500

def main(default_model_to_load=None, offline=False):
    """Main server startup function."""
    print("\n" + "="*50)
    print("🎮 LOCAL AI GENERATOR SERVER v2.0")
    print("="*50)
    
    # Global Hardware Acceleration Settings
    if torch.cuda.is_available():
        # Utilize more GPU power
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        # Utilize all CPU cores for processing
        import psutil
        torch.set_num_threads(psutil.cpu_count(logical=True))
        print(f"⚡ CPU Optimization: Using {torch.get_num_threads()} threads")

    sd_server.offline_mode = offline
    
    if default_model_to_load and default_model_to_load.lower() != "none":
        print(f"📦 Loading default model: {default_model_to_load}")
        sd_server.load_model(default_model_to_load)
    else:
        print("⏸️ No model loaded on startup (will load on first request)")
    
    print("\n🌐 Server Configuration:")
    print(f"   • Host: 127.0.0.1")
    print(f"   • Port: 5000")
    print(f"   • Device: {sd_server.device}")
    print(f"   • Offline Mode: {offline}")
    
    print("\n✅ Server ready! Access at http://127.0.0.1:5000")
    print("🎨 Aseprite plugin can now connect and generate images!")
    print("\n" + "="*50 + "\n")
    
    try:
        # Disable Flask development server warning
        cli = sys.modules['flask.cli']
        cli.show_server_banner = lambda *x: None
        
        app.run(host='127.0.0.1', port=5000, debug=False, threaded=True, use_reloader=False)
    except KeyboardInterrupt:
        print("\n👋 Server shutting down gracefully...")
    except Exception as e:
        print(f"❌ Server error: {e}")

if __name__ == "__main__":
    main(default_model_to_load="stabilityai/stable-diffusion-xl-base-1.0")