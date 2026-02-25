"""
Generate images via the ComfyUI API.
Demonstrates the ComfyUI HTTP API (prompt queueing, polling, and download).

Prerequisites:
  1. ComfyUI running: ./scripts/start_comfyui.sh
  2. A checkpoint model placed in ~/comfyui/models/checkpoints/
     e.g. FLUX.1-schnell: https://huggingface.co/black-forest-labs/FLUX.1-schnell

Usage:
  python examples/python/image_gen_comfyui.py --prompt "a cyberpunk cityscape"
  python examples/python/image_gen_comfyui.py --prompt "..." --workflow flux_schnell
"""

import argparse
import io
import json
import os
import sys
import time
import urllib.request
import uuid
from pathlib import Path

from dotenv import load_dotenv
from PIL import Image
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TimeElapsedColumn

load_dotenv()
console = Console()

COMFYUI_URL  = os.getenv("COMFYUI_BASE_URL", "http://localhost:8188").rstrip("/")
OUTPUT_DIR   = Path("outputs/images")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Workflow definitions (minimal API-format graphs)
# ---------------------------------------------------------------------------
def sdxl_workflow(prompt: str, negative: str = "", seed: int = -1) -> dict:
    """Standard SDXL txt2img workflow."""
    return {
        "3": {"class_type": "KSampler", "inputs": {
            "seed": seed if seed >= 0 else int(time.time()) % 2**32,
            "steps": 20, "cfg": 7.0, "sampler_name": "euler",
            "scheduler": "normal", "denoise": 1.0,
            "model": ["4", 0], "positive": ["6", 0], "negative": ["7", 0],
            "latent_image": ["5", 0],
        }},
        "4": {"class_type": "CheckpointLoaderSimple", "inputs": {
            "ckpt_name": "sd_xl_base_1.0.safetensors"
        }},
        "5": {"class_type": "EmptyLatentImage", "inputs": {
            "batch_size": 1, "height": 1024, "width": 1024,
        }},
        "6": {"class_type": "CLIPTextEncode", "inputs": {
            "text": prompt, "clip": ["4", 1],
        }},
        "7": {"class_type": "CLIPTextEncode", "inputs": {
            "text": negative or "blurry, low quality, distorted",
            "clip": ["4", 1],
        }},
        "8": {"class_type": "VAEDecode", "inputs": {
            "samples": ["3", 0], "vae": ["4", 2],
        }},
        "9": {"class_type": "SaveImage", "inputs": {
            "filename_prefix": "output", "images": ["8", 0],
        }},
    }


def flux_schnell_workflow(prompt: str, seed: int = -1) -> dict:
    """FLUX.1-schnell (4-step) txt2img workflow."""
    return {
        "1": {"class_type": "UNETLoader", "inputs": {
            "unet_name": "flux1-schnell.safetensors", "weight_dtype": "default",
        }},
        "2": {"class_type": "CLIPLoader", "inputs": {
            "clip_name1": "t5xxl_fp16.safetensors",
            "clip_name2": "clip_l.safetensors",
            "type": "flux",
        }},
        "3": {"class_type": "VAELoader", "inputs": {
            "vae_name": "ae.safetensors",
        }},
        "4": {"class_type": "CLIPTextEncodeFlux", "inputs": {
            "clip_l": prompt, "t5xxl": prompt, "guidance": 3.5, "clip": ["2", 0],
        }},
        "5": {"class_type": "EmptySD3LatentImage", "inputs": {
            "width": 1024, "height": 1024, "batch_size": 1,
        }},
        "6": {"class_type": "BasicScheduler", "inputs": {
            "model": ["1", 0], "scheduler": "simple", "steps": 4, "denoise": 1.0,
        }},
        "7": {"class_type": "SamplerCustomAdvanced", "inputs": {
            "noise": ["8", 0], "guider": ["9", 0],
            "sampler": ["10", 0], "sigmas": ["6", 0], "latent_image": ["5", 0],
        }},
        "8": {"class_type": "RandomNoise", "inputs": {
            "noise_seed": seed if seed >= 0 else int(time.time()) % 2**32,
        }},
        "9": {"class_type": "BasicGuider", "inputs": {
            "model": ["1", 0], "conditioning": ["4", 0],
        }},
        "10": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "11": {"class_type": "VAEDecode", "inputs": {
            "samples": ["7", 0], "vae": ["3", 0],
        }},
        "12": {"class_type": "SaveImage", "inputs": {
            "filename_prefix": "flux_output", "images": ["11", 0],
        }},
    }


# ---------------------------------------------------------------------------
# ComfyUI API helpers
# ---------------------------------------------------------------------------
def queue_prompt(workflow: dict, client_id: str) -> str:
    payload = json.dumps({"prompt": workflow, "client_id": client_id}).encode()
    req = urllib.request.Request(
        f"{COMFYUI_URL}/prompt",
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read())["prompt_id"]


def get_history(prompt_id: str) -> dict:
    with urllib.request.urlopen(f"{COMFYUI_URL}/history/{prompt_id}") as r:
        return json.loads(r.read())


def get_image(filename: str, subfolder: str, folder_type: str) -> bytes:
    import urllib.parse
    params = urllib.parse.urlencode({
        "filename": filename, "subfolder": subfolder, "type": folder_type,
    })
    with urllib.request.urlopen(f"{COMFYUI_URL}/view?{params}") as r:
        return r.read()


def generate(workflow: dict, client_id: str, timeout: int = 300) -> list[Path]:
    """Queue a workflow and wait for it to finish. Returns saved image paths."""
    prompt_id = queue_prompt(workflow, client_id)
    console.print(f"[dim]Queued prompt_id: {prompt_id}[/]")

    deadline = time.time() + timeout
    with Progress(SpinnerColumn(), "[progress.description]{task.description}",
                  TimeElapsedColumn(), console=console) as progress:
        task = progress.add_task("Generating…", total=None)
        while time.time() < deadline:
            history = get_history(prompt_id)
            if prompt_id in history:
                break
            time.sleep(1.0)
        else:
            raise TimeoutError(f"Generation timed out after {timeout}s.")
        progress.update(task, description="Done!", completed=True)

    outputs = history[prompt_id]["outputs"]
    saved: list[Path] = []
    for node_id, node_output in outputs.items():
        for img_meta in node_output.get("images", []):
            img_bytes = get_image(img_meta["filename"], img_meta["subfolder"], img_meta["type"])
            img = Image.open(io.BytesIO(img_bytes))
            out_path = OUTPUT_DIR / img_meta["filename"]
            img.save(out_path)
            saved.append(out_path)
            console.print(f"[green]Saved:[/] {out_path}  ({img.size[0]}×{img.size[1]})")
    return saved


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate images via ComfyUI.")
    p.add_argument("--prompt",   default="a cyberpunk cityscape at night, photorealistic")
    p.add_argument("--negative", default="", help="Negative prompt (SDXL only)")
    p.add_argument("--workflow", choices=["sdxl", "flux_schnell"], default="sdxl")
    p.add_argument("--seed",     type=int, default=-1, help="-1 = random")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    client_id = str(uuid.uuid4())
    try:
        if args.workflow == "flux_schnell":
            wf = flux_schnell_workflow(args.prompt, args.seed)
        else:
            wf = sdxl_workflow(args.prompt, args.negative, args.seed)

        console.print(f"[bold]Workflow:[/] {args.workflow}")
        console.print(f"[bold]Prompt:[/]   {args.prompt}\n")
        paths = generate(wf, client_id)
        console.print(f"\n[green bold]Generated {len(paths)} image(s).[/]")
    except KeyboardInterrupt:
        sys.exit(0)
    except Exception:
        console.print_exception()
        console.print(f"\n[red]Is ComfyUI running?[/] Try: ./scripts/start_comfyui.sh")
        sys.exit(1)
