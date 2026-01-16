"""
Sprite sheet generation for PixelAI.
"""
from PIL import Image

def create_sprite_sheet(frames, columns=None):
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
    return sprite_sheet, {
        "columns": columns, 
        "rows": rows, 
        "frame_width": frame_width, 
        "frame_height": frame_height
    }
