#!/usr/bin/env python3
"""Download the Steppe latent upscaler / translator weights and the VAEs they work with.

Name              File                                                       Size      sd.cpp
wan-200m          models/steppe/steppe_wan_2_1_200M_1step.safetensors        ~445 MB   yes (default upscaler)
wan-20m           models/steppe/steppe_wan_2_1_20M_1step.safetensors         ~39 MB    yes (lite)
wan-200m-base     models/steppe/steppe_wan_2_1_200M_base.safetensors         ~444 MB   no (multi step)
flux2-200m        models/steppe/steppe_flux_2_200M_1step.safetensors         ~385 MB   yes
flux2-20m         models/steppe/steppe_flux_2_20M_1step.safetensors          ~40 MB    yes (lite)
flux2-200m-base   models/steppe/steppe_flux_2_200M_base.safetensors          ~384 MB   no (multi step)
h3-flux2-200m     models/steppe/steppe_h3_to_flux_2_200M_1step.safetensors   ~385 MB   yes (translator)
h3-flux2-200m-base models/steppe/steppe_h3_to_flux_2_200M_base.safetensors   ~384 MB   no (multi step)
wan-vae           models/vae/wan_2.1_vae.safetensors                         ~254 MB   Wan 2.1 VAE
flux2-vae         models/vae/flux2-vae.safetensors                           ~336 MB   FLUX.2 VAE
h3-image-vae      models/vae/minimax_h3_image_vae_fp16.safetensors           ~1.2 GB   MiniMax-H3-Image VAE

Groups: wan (wan-vae, wan-200m, wan-20m), flux2 (flux2-vae, flux2-200m, flux2-20m),
        h3 (h3-image-vae, flux2-vae, h3-flux2-200m), base (the multi step models), all.

Usage:
  python GetModelWeight.py                       # wan-vae + wan-200m
  python GetModelWeight.py --models wan flux2    # everything for both upscalers
  python GetModelWeight.py --models all --dir D:/models

Only the Python standard library is used. Existing complete files are skipped;
interrupted downloads resume from the partial ".part" file.
"""

import argparse
import os
import sys
import time
import urllib.request

HF = "https://huggingface.co"
MODELS = {
    "wan-200m": ("steppe", "steppe_wan_2_1_200M_1step.safetensors", f"{HF}/TensorForger/Steppe-Wan2.1"),
    "wan-20m": ("steppe", "steppe_wan_2_1_20M_1step.safetensors", f"{HF}/TensorForger/Steppe-Wan2.1"),
    "wan-200m-base": ("steppe", "steppe_wan_2_1_200M_base.safetensors", f"{HF}/TensorForger/Steppe-Wan2.1"),
    "flux2-200m": ("steppe", "steppe_flux_2_200M_1step.safetensors", f"{HF}/TensorForger/Steppe-Flux.2"),
    "flux2-20m": ("steppe", "steppe_flux_2_20M_1step.safetensors", f"{HF}/TensorForger/Steppe-Flux.2"),
    "flux2-200m-base": ("steppe", "steppe_flux_2_200M_base.safetensors", f"{HF}/TensorForger/Steppe-Flux.2"),
    "h3-flux2-200m": ("steppe", "steppe_h3_to_flux_2_200M_1step.safetensors", f"{HF}/TensorForger/Steppe-H3-to-Flux.2"),
    "h3-flux2-200m-base": ("steppe", "steppe_h3_to_flux_2_200M_base.safetensors", f"{HF}/TensorForger/Steppe-H3-to-Flux.2"),
    "wan-vae": ("vae", "wan_2.1_vae.safetensors", f"{HF}/Comfy-Org/Wan_2.1_ComfyUI_repackaged", "split_files/vae/"),
    "flux2-vae": ("vae", "flux2-vae.safetensors", f"{HF}/Comfy-Org/flux2-dev", "split_files/vae/"),
    "h3-image-vae": ("vae", "minimax_h3_image_vae_fp16.safetensors", f"{HF}/Comfy-Org/MiniMax-H3-Image", "vae/"),
}
GROUPS = {
    "wan": ["wan-vae", "wan-200m", "wan-20m"],
    "flux2": ["flux2-vae", "flux2-200m", "flux2-20m"],
    "h3": ["h3-image-vae", "flux2-vae", "h3-flux2-200m"],
    "base": ["wan-200m-base", "flux2-200m-base", "h3-flux2-200m-base"],
    "all": list(MODELS),
}
DEFAULT = ["wan-vae", "wan-200m"]
CHUNK = 1 << 20
USER_AGENT = "GetModelWeight/1.0"


def file_url(entry):
    _, file_name, repository, *subfolder = entry
    return f"{repository}/resolve/main/{subfolder[0] if subfolder else ''}{file_name}"


def remote_size(url):
    request = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request) as response:
        length = response.headers.get("Content-Length")
        return int(length) if length else None


def format_mb(size):
    return f"{size / (1 << 20):,.1f} MB"


def download(url, path):
    total = remote_size(url)
    if os.path.isfile(path) and (total is None or os.path.getsize(path) == total):
        print(f"  already present: {path}")
        return
    part = path + ".part"
    done = os.path.getsize(part) if os.path.isfile(part) else 0
    headers = {"User-Agent": USER_AGENT}
    if done and total and done < total:
        headers["Range"] = f"bytes={done}-"
    else:
        done = 0
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request) as response:
        if done and response.status != 206:
            done = 0
        start = time.time()
        received = 0
        with open(part, "ab" if done else "wb") as out:
            while True:
                chunk = response.read(CHUNK)
                if not chunk:
                    break
                out.write(chunk)
                received += len(chunk)
                current = done + received
                speed = received / max(time.time() - start, 1e-6)
                if total:
                    status = f"{100 * current / total:5.1f}%  {format_mb(current)} / {format_mb(total)}"
                else:
                    status = format_mb(current)
                print(f"\r  {status}  {format_mb(speed)}/s   ", end="", flush=True)
    print()
    if total and os.path.getsize(part) != total:
        raise RuntimeError(f"incomplete download ({os.path.getsize(part)} of {total} bytes), run again to resume")
    os.replace(part, path)
    print(f"  saved: {path}")


def main():
    parser = argparse.ArgumentParser(description="Download Steppe model weights and the matching VAEs.")
    parser.add_argument("--models", nargs="+", default=DEFAULT, choices=[*MODELS, *GROUPS],
                        help="files or groups to download (default: wan-vae wan-200m)")
    parser.add_argument("--dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "models"),
                        help="models directory (default: ./models next to this script)")
    args = parser.parse_args()
    names = list(dict.fromkeys(name for item in args.models for name in GROUPS.get(item, [item])))

    failed = []
    for name in names:
        folder, file_name = MODELS[name][:2]
        target_dir = os.path.join(args.dir, folder)
        os.makedirs(target_dir, exist_ok=True)
        print(f"[{name}] {file_name}")
        try:
            download(file_url(MODELS[name]), os.path.join(target_dir, file_name))
        except Exception as error:  # report every file, then exit non-zero
            print(f"\n  failed: {error}")
            failed.append(name)
    if failed:
        print(f"Failed: {', '.join(failed)}")
        return 1
    print("All requested model weights are ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
