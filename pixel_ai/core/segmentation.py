"""
BiRefNet background removal for PixelAI.
"""
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import numpy as np
from transformers import AutoModelForImageSegmentation

class SegmentationEngine:
    def __init__(self, device="cuda", offline_mode=False):
        self.device = device
        self.offline_mode = offline_mode
        self.model = None
        self.processor = None

    def load_model(self):
        """Loads the BiRefNet model for professional background removal."""
        if self.model:
            return True
            
        print("📦 Loading BiRefNet model for background removal...")
        
        try:
            model_name = 'zhengpeng7/BiRefNet'
            
            # Create processor for image preprocessing
            self.processor = transforms.Compose([
                transforms.Resize((352, 352), interpolation=transforms.InterpolationMode.BILINEAR),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ])
            
            # Load the segmentation model
            self.model = AutoModelForImageSegmentation.from_pretrained(
                model_name,
                trust_remote_code=True,
                local_files_only=self.offline_mode
            )
            self.model.to(self.device)
            self.model.eval()
            
            print("✅ BiRefNet model loaded successfully")
            return True
            
        except Exception as e:
            print(f"❌ Error loading BiRefNet model: {e}")
            return False

    def remove_background(self, pil_image):
        """Uses BiRefNet to create a high-quality transparency mask."""
        if not self.load_model():
            raise Exception("Background removal model could not be loaded.")
            
        print("🎭 Removing background with BiRefNet...")
        try:
            with torch.no_grad():
                # Convert to RGB for processing
                rgb_image = pil_image.convert("RGB")
                
                # Preprocess image
                input_tensor = self.processor(rgb_image).unsqueeze(0).to(self.device)
                
                # Generate mask
                outputs = self.model(input_tensor)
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
