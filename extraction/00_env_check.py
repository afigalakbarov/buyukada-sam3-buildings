"""00_env_check.py - Ortam ve sürüm kontrolü. Çıktı: versions.txt (makaleye girecek)."""
import sys, platform, subprocess, datetime
lines=[f"date: {datetime.datetime.now():%Y-%m-%d %H:%M}", f"python: {sys.version.split()[0]} ({platform.platform()})"]
def ver(mod, attr="__version__"):
    try:
        m=__import__(mod); return getattr(m, attr, "?")
    except Exception as e: return f"MISSING ({e.__class__.__name__})"
for mod in ["torch","samgeo","geopandas","shapely","rasterio","pyogrio","fiona","numpy","cv2","buildingregulariser","scipy","huggingface_hub"]:
    lines.append(f"{mod}: {ver(mod)}")
try:
    import torch; lines.append(f"cuda available: {torch.cuda.is_available()} | torch cuda: {torch.version.cuda} | gpu: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else '-'} | vram GB: {torch.cuda.get_device_properties(0).total_memory/1e9:.1f}" if torch.cuda.is_available() else "cuda available: False")
except Exception as e: lines.append(f"torch check failed: {e}")
try:
    from samgeo import SamGeo3; lines.append("SamGeo3 import: OK")
except Exception as e: lines.append(f"SamGeo3 import: FAILED -> {e}")
try:
    from huggingface_hub import HfApi, whoami
    try: lines.append(f"HF user: {whoami().get('name')}")
    except Exception as e: lines.append(f"HF login: NOT LOGGED IN ({e.__class__.__name__}) -> huggingface-cli login")
    try: HfApi().model_info("facebook/sam3"); lines.append("HF facebook/sam3 access: OK")
    except Exception as e: lines.append(f"HF facebook/sam3 access: FAILED ({e.__class__.__name__}) -> https://huggingface.co/facebook/sam3 sayfasinda erisim iste")
except Exception as e: lines.append(f"huggingface_hub: {e}")
try:
    pf=subprocess.run([sys.executable,"-m","pip","freeze"],capture_output=True,text=True).stdout; open("pip_freeze.txt","w").write(pf); lines.append("pip freeze -> pip_freeze.txt")
except Exception as e: lines.append(f"pip freeze failed: {e}")
open("versions.txt","w",encoding="utf-8").write("\n".join(lines)+"\n"); print("\n".join(lines))
