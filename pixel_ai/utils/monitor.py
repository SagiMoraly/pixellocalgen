"""
System monitoring utility for PixelAI.
"""
import psutil
import torch
import os

def get_system_stats():
    """Returns a string with CPU, RAM and GPU usage stats."""
    try:
        # RAM usage
        ram = psutil.virtual_memory()
        ram_used = ram.used / (1024**3)
        ram_total = ram.total / (1024**3)
        ram_percent = ram.percent
        
        # CPU usage
        cpu_percent = psutil.cpu_percent()
        
        stats = f"CPU: {cpu_percent:.0f}% | RAM: {ram_used:.1f}/{ram_total:.1f}GB ({ram_percent:.0f}%)"
        
        # GPU usage
        if torch.cuda.is_available():
            try:
                # Use torch.cuda to get memory info
                gpu_mem_alloc = torch.cuda.memory_allocated() / (1024**3)
                gpu_mem_reserved = torch.cuda.memory_reserved() / (1024**3)
                gpu_mem_total = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                
                # If we want utilization like nvidia-smi, we might need pynvml, 
                # but memory is usually more important for SD.
                stats += f" | GPU VRAM: {gpu_mem_alloc:.1f}/{gpu_mem_total:.1f}GB"
            except Exception:
                stats += " | GPU: Error"
        
        return stats
    except Exception as e:
        return f"Stats Error: {str(e)}"

def format_stats_for_tqdm():
    """Returns stats in a compact format suitable for tqdm postfix."""
    try:
        ram = psutil.virtual_memory()
        cpu = psutil.cpu_percent()
        
        ram_gb = ram.used / (1024**3)
        
        gpu_info = ""
        if torch.cuda.is_available():
            gpu_vram = torch.cuda.memory_allocated() / (1024**3)
            gpu_info = f", VRAM:{gpu_vram:.1f}G"
            
        return f"CPU:{cpu:.0f}%, RAM:{ram_gb:.1f}G{gpu_info}"
    except:
        return ""
