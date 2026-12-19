import os
import subprocess
import urllib.request
from pathlib import Path

import runpod

APP_DIR = Path("/app/RelayVSR")
WEIGHTS_DIR = APP_DIR / "weights"


def download_weights():
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

    required = [
        WEIGHTS_DIR / "flash.safetensors",
        WEIGHTS_DIR / "wan.safetensors",
    ]

    if not all(path.exists() for path in required):
        subprocess.run(
            [
                "uvx", "hf", "download",
                "kopper/RelayVSR",
                "flash.safetensors",
                "wan.safetensors",
                "--local-dir", str(WEIGHTS_DIR),
            ],
            cwd=APP_DIR,
            check=True,
        )


def handler(job):
    data = job.get("input", {})

    input_url = data.get("input_url")
    output_url = data.get("output_upload_url")

    if not input_url or not output_url:
        raise ValueError(
            "input_url and output_upload_url are required"
        )

    input_path = APP_DIR / "input_video.mp4"
    output_path = APP_DIR / "output_x4.mp4"

    try:
        download_weights()

        urllib.request.urlretrieve(input_url, input_path)

        subprocess.run(
            [
                "uv", "run", "--no-sync",
                "python", "inference.py",
                "--input", str(input_path),
                "--output", str(output_path),
                "--dtype", "bf16",
            ],
            cwd=APP_DIR,
            check=True,
        )

        request = urllib.request.Request(
            output_url,
            data=output_path.read_bytes(),
            method="PUT",
            headers={"Content-Type": "video/mp4"},
        )

        with urllib.request.urlopen(request) as response:
            if response.status not in (200, 201, 204):
                raise RuntimeError("Output upload failed")

        return {"status": "completed"}

    finally:
        input_path.unlink(missing_ok=True)
        output_path.unlink(missing_ok=True)


runpod.serverless.start({"handler": handler})
