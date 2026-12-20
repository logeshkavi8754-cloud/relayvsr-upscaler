import subprocess
import urllib.request
from pathlib import Path
import runpod

APP_DIR = Path("/app/RelayVSR")
WEIGHTS_DIR = APP_DIR / "weights"

def download_weights():
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    required = [WEIGHTS_DIR / "flash.safetensors", WEIGHTS_DIR / "wan.safetensors"]
    if not all(p.is_file() and p.stat().st_size > 0 for p in required):
        subprocess.run(["uvx","hf","download","kopper/RelayVSR","flash.safetensors","wan.safetensors","--local-dir",str(WEIGHTS_DIR)], cwd=APP_DIR, check=True)

def handler(job):
    data = job.get("input", {})
    input_url = data.get("input_url")
    output_url = data.get("output_upload_url")
    resolution = data.get("resolution", "1080p")
    if not input_url or not output_url:
        raise ValueError("input_url and output_upload_url are required")
    if resolution not in ("1080p", "4k"):
        raise ValueError("resolution must be 1080p or 4k")

    input_path = APP_DIR / "input_video.mp4"
    raw_output = APP_DIR / "output_x4.mp4"
    final_output = APP_DIR / "output_final.mp4"
    try:
        download_weights()
        urllib.request.urlretrieve(input_url, input_path)
        # Official RelayVSR inference uses both Flash and Wan checkpoints together.
        subprocess.run(["uv","run","--no-sync","python","inference.py","--input",str(input_path),"--output",str(raw_output),"--dtype","bf16"], cwd=APP_DIR, check=True)
        height = "2160" if resolution == "4k" else "1080"
        # RelayVSR output has no audio; restore source audio and scale to requested height.
        subprocess.run(["ffmpeg","-y","-i",str(raw_output),"-i",str(input_path),"-map","0:v:0","-map","1:a?","-vf",f"scale=-2:{height}","-c:v","libx264","-preset","veryfast","-crf","18","-pix_fmt","yuv420p","-c:a","aac","-b:a","192k","-shortest",str(final_output)], cwd=APP_DIR, check=True)
        req=urllib.request.Request(output_url,data=final_output.read_bytes(),method="PUT",headers={"Content-Type":"video/mp4"})
        with urllib.request.urlopen(req,timeout=3600) as resp:
            if resp.status not in (200,201,204):
                raise RuntimeError(f"Output upload failed: HTTP {resp.status}")
        return {"status":"completed","resolution":resolution}
    finally:
        for p in (input_path,raw_output,final_output):
            p.unlink(missing_ok=True)

runpod.serverless.start({"handler":handler})
