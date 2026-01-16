"""
Pixel art processing utilities for PixelAI.
"""
from PIL import Image
import numpy as np

def process_for_pixel_art(image, target_size=(64, 64), colors=16):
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

def process_animation_frames(frames, target_size=(64, 64), colors=16, remove_bg_fn=None):
    """Process animation frames for pixel art consistency."""
    print(f"🖼️ Processing {len(frames)} frames for pixel art...")
    
    processed_frames = []
    reference_palette = None
    
    for i, frame in enumerate(frames):
        # Remove background if requested
        if remove_bg_fn:
            frame = remove_bg_fn(frame)
        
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
                    quantized.putpalette(reference_palette)
                
                processed = quantized.convert('RGBA')
                processed.putalpha(alpha)
            else:
                if reference_palette is None:
                    quantized = processed.quantize(colors=colors, method=Image.MEDIANCUT)
                    reference_palette = quantized.getpalette()
                else:
                    quantized = processed.quantize(colors=colors, method=Image.MEDIANCUT)
                    quantized.putpalette(reference_palette)
                processed = quantized.convert('RGB')
        
        processed_frames.append(processed)
    
    print("✅ Animation frames processed")
    return processed_frames
