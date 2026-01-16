"""
Configuration and constants for PixelAI.
"""
import os

DEFAULT_SETTINGS = {
    "num_inference_steps": 30,
    "guidance_scale": 7.5,
    "negative_prompt": "blurry, smooth, antialiased, realistic, photographic, 3d render, low quality",
    "pixel_art_prompt_suffix": ", pixel art, 8bit style, game sprite"
}

# Animation presets following pixel art principles
ANIMATION_PRESETS = {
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

MODELS_DIR = "models"
LORAS_DIR = "loras"
CACHE_DIR = "cache"

AVAILABLE_MODELS = [
    "stabilityai/stable-diffusion-xl-base-1.0",
    "runwayml/stable-diffusion-v1-5"
]

LORA_COMPATIBILITY = {
    "sdxl": [
        "None"
    ],
    "sd15": [
        "None"
    ]
}
