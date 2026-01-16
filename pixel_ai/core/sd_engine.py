"""
Stable Diffusion engine for PixelAI.
"""
import os
import torch
import random
from diffusers import (
    StableDiffusionPipeline, 
    StableDiffusionXLPipeline, 
    AutoencoderKL
)
from tqdm.auto import tqdm
from ..utils.monitor import format_stats_for_tqdm
from ..utils.config import DEFAULT_SETTINGS

class SDEngine:
    def __init__(self, device="cuda", offline_mode=False):
        self.device = device
        self.offline_mode = offline_mode
        self.pipeline = None
        self.current_model = None
        self.model_cache = {}
        
        # Optimize PyTorch for maximum performance
        if self.device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.benchmark = True
            torch.backends.cudnn.deterministic = False

    def load_model(self, model_name="stabilityai/stable-diffusion-xl-base-1.0"):
        """Load and cache AI models for efficient generation."""
        try:
            if self.current_model == model_name and self.pipeline:
                return True
                
            # Check cache first
            if model_name in self.model_cache:
                print(f"⚡ Loading {model_name} from cache...")
                self.pipeline = self.model_cache[model_name]
                self.current_model = model_name
                return True
            
            print(f"📥 Loading base model: {model_name}")
            precision = torch.float16 if self.device == "cuda" else torch.float32
            
            # Load appropriate pipeline based on model type
            if "xl" in model_name.lower():
                print("🔧 Loading SDXL pipeline with optimized VAE...")
                vae = AutoencoderKL.from_pretrained(
                    "madebyollin/sdxl-vae-fp16-fix",
                    torch_dtype=precision,
                    local_files_only=self.offline_mode
                )
                self.pipeline = StableDiffusionXLPipeline.from_pretrained(
                    model_name,
                    vae=vae,
                    torch_dtype=precision,
                    use_safetensors=True,
                    local_files_only=self.offline_mode,
                    low_cpu_mem_usage=True
                )
            else:
                print("🔧 Loading SD 1.5 pipeline...")
                self.pipeline = StableDiffusionPipeline.from_pretrained(
                    model_name,
                    torch_dtype=precision,
                    use_safetensors=True,
                    local_files_only=self.offline_mode,
                    low_cpu_mem_usage=True
                )
            
            # Move to device and optimize
            self.pipeline = self.pipeline.to(self.device)
            
            # Performance Optimizations
            print("🚀 Applying GPU hardware accelerations...")
            try:
                # Use memory efficient attention if xformers is available
                self.pipeline.enable_xformers_memory_efficient_attention()
                print("  • xformers enabled")
            except Exception:
                # Fallback to PyTorch 2.0+ SDPA if xformers fails
                # This is automatic in newer diffusers, but we can be explicit
                print("  • using standard SDPA attention")

            # Optimization for larger images and RAM/VRAM efficiency
            self.pipeline.vae.enable_slicing()
            self.pipeline.vae.enable_tiling()
            
            # Model loading strategy: utilization vs footprint
            # For speed, we keep the model in VRAM (don't use cpu_offload)
            
            # Cache the model for future use
            self.model_cache[model_name] = self.pipeline
            self.current_model = model_name
            
            print(f"✅ Model loaded successfully: {model_name}")
            return True
            
        except Exception as e:
            print(f"❌ Error loading model {model_name}: {str(e)}")
            return False

    def generate_image(self, prompt, lora_model=None, lora_strength=1.0, **kwargs):
        """Generate images with LoRA style control and optimized settings."""
        if not self.pipeline:
            raise Exception("No base model loaded. Please load a model first.")
            
        try:
            print(f"🎨 Generating image with prompt: '{prompt[:50]}...'")
            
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
                            self.pipeline.load_lora_weights(lora_path, weight_name=weight_name)
                        else:
                            self.pipeline.load_lora_weights(lora_model)
                        
                        precision = torch.float16 if self.device == "cuda" else torch.float32
                        self.pipeline.to(precision)
                        pipeline_kwargs["cross_attention_kwargs"] = {"scale": float(lora_strength)}
                    except Exception as e:
                        print(f"❌ Error loading LoRA: {e}")
                        lora_model = None # Reset so we don't try to unload later
            
            # Merge settings
            gen_params = DEFAULT_SETTINGS.copy()
            gen_params.update(kwargs)
            
            # Dimensions logic
            if "width" not in kwargs or "height" not in kwargs:
                if "xl" in self.current_model.lower():
                    gen_params.setdefault('width', 1024)
                    gen_params.setdefault('height', 1024)
                else:
                    gen_params.setdefault('width', 512)
                    gen_params.setdefault('height', 512)
            
            # Prompt enhancement
            if "pixel art" not in prompt.lower():
                prompt += gen_params["pixel_art_prompt_suffix"]
            
            # Seed logic
            seed = gen_params.get("seed", -1)
            generator = torch.Generator(device=self.device)
            if seed is not None and int(seed) != -1:
                generator.manual_seed(int(seed))
            else:
                seed = random.randint(0, 2**32 - 1)
                generator.manual_seed(seed)
            
            pipeline_kwargs.update({
                "prompt": prompt,
                "negative_prompt": gen_params["negative_prompt"],
                "width": gen_params["width"],
                "height": gen_params["height"],
                "num_inference_steps": int(gen_params["num_inference_steps"]),
                "guidance_scale": float(gen_params["guidance_scale"]),
                "generator": generator
            })
            
            # Inference mode for better performance
            with torch.inference_mode():
                num_steps = int(gen_params["num_inference_steps"])
                with tqdm(total=num_steps, desc="🎨 Generating", unit="step", leave=False) as pbar:
                    def progress_callback(step, timestep, latents):
                        pbar.update(1)
                        pbar.set_postfix_str(format_stats_for_tqdm(), refresh=True)
                    
                    self.pipeline.set_progress_bar_config(disable=True)
                    result = self.pipeline(**pipeline_kwargs, callback=progress_callback, callback_steps=1)
                    self.pipeline.set_progress_bar_config(disable=False)
                
            return result.images[0], generator.initial_seed()
        
        finally:
            if lora_model and lora_model.lower() not in ['none', ''] and hasattr(self.pipeline, "unload_lora_weights"):
                self.pipeline.unload_lora_weights()
