"""
AnimateDiff engine for PixelAI.
"""
import os
import torch
import random
from diffusers import AnimateDiffPipeline, MotionAdapter, DDIMScheduler
from tqdm.auto import tqdm
from ..utils.monitor import format_stats_for_tqdm
from ..utils.config import DEFAULT_SETTINGS, ANIMATION_PRESETS

class AnimationEngine:
    def __init__(self, device="cuda", offline_mode=False):
        self.device = device
        self.offline_mode = offline_mode
        self.pipeline = None
        self.motion_adapter = None
        
        # Optimize PyTorch for maximum performance
        if self.device == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.benchmark = True

    def load_model(self, base_model="runwayml/stable-diffusion-v1-5"):
        """Load AnimateDiff pipeline for animation generation."""
        if self.pipeline:
            return True
            
        print("📦 Loading AnimateDiff motion adapter...")
        
        try:
            precision = torch.float16 if self.device == "cuda" else torch.float32
            
            motion_adapter_id = "guoyww/animatediff-motion-adapter-v1-5-2"
            self.motion_adapter = MotionAdapter.from_pretrained(
                motion_adapter_id,
                torch_dtype=precision,
                local_files_only=self.offline_mode
            )
            
            self.pipeline = AnimateDiffPipeline.from_pretrained(
                base_model,
                motion_adapter=self.motion_adapter,
                torch_dtype=precision,
                local_files_only=self.offline_mode,
                low_cpu_mem_usage=True
            )
            
            self.pipeline.scheduler = DDIMScheduler.from_config(
                self.pipeline.scheduler.config,
                beta_schedule="linear",
                clip_sample=False
            )
            
            self.pipeline = self.pipeline.to(self.device)
            
            # Performance Optimizations
            print("🚀 Applying GPU hardware accelerations for Animation...")
            try:
                self.pipeline.enable_xformers_memory_efficient_attention()
                print("  • xformers enabled")
            except Exception:
                print("  • using standard SDPA attention")

            self.pipeline.vae.enable_slicing()
            self.pipeline.vae.enable_tiling()
            
            print("✅ AnimateDiff model loaded successfully")
            return True
            
        except Exception as e:
            print(f"❌ Error loading AnimateDiff model: {e}")
            return False

    def generate_animation(self, prompt, animation_type="idle", frame_count=None, 
                          motion_scale=None, lora_model=None, lora_strength=1.0, **kwargs):
        """Generate animation frames using AnimateDiff."""
        if not self.pipeline:
            if not self.load_model():
                raise Exception("Failed to load animation model.")
        
        try:
            preset = ANIMATION_PRESETS.get(animation_type, ANIMATION_PRESETS["custom"])
            num_frames = frame_count if frame_count else preset["frames"]
            scale = motion_scale if motion_scale is not None else preset["motion_scale"]
            num_frames = max(4, min(16, num_frames))
            
            full_prompt = prompt
            if "pixel art" not in prompt.lower():
                full_prompt += DEFAULT_SETTINGS["pixel_art_prompt_suffix"]
            full_prompt += preset["prompt_suffix"]
            
            pipeline_kwargs = {}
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
                        print(f"✅ LoRA loaded successfully")
                    except Exception as e:
                        print(f"❌ Error loading LoRA: {e}")
                        lora_model = None
            
            gen_params = DEFAULT_SETTINGS.copy()
            gen_params.update(kwargs)
            
            seed = gen_params.get("seed", -1)
            generator = torch.Generator(device=self.device)
            if seed is not None and int(seed) != -1:
                generator.manual_seed(int(seed))
            else:
                seed = random.randint(0, 2**32 - 1)
                generator.manual_seed(seed)
            
            pipeline_kwargs.update({
                "prompt": full_prompt,
                "negative_prompt": gen_params["negative_prompt"] + ", flickering, jittery, inconsistent",
                "num_frames": num_frames,
                "num_inference_steps": int(gen_params.get("num_inference_steps", 25)),
                "guidance_scale": float(gen_params.get("guidance_scale", 7.5)),
                "width": 512,
                "height": 512,
                "generator": generator
            })
            
            # Use inference mode for speed
            with torch.inference_mode():
                num_steps = int(gen_params.get("num_inference_steps", 25))
                with tqdm(total=num_steps, desc="🎬 Animating", unit="step", leave=False) as pbar:
                    def anim_progress_callback(step, timestep, latents):
                        pbar.update(1)
                        pbar.set_postfix_str(format_stats_for_tqdm(), refresh=True)
                    
                    self.pipeline.set_progress_bar_config(disable=True)
                    result = self.pipeline(**pipeline_kwargs, callback=anim_progress_callback, callback_steps=1)
                    self.pipeline.set_progress_bar_config(disable=False)
                
            return result.frames[0], seed
            
        finally:
            if lora_model and lora_model.lower() not in ['none', ''] and hasattr(self.pipeline, "unload_lora_weights"):
                self.pipeline.unload_lora_weights()
