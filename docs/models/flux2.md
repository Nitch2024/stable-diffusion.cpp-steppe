# FLUX.2

FLUX.2 supports text-to-image generation and reference-image editing. Choose
the text encoder matching the transformer variant.

## Model files

### Flux.2-dev

| Component | Weights and downloads | CLI option | Requirement |
| --- | --- | --- | --- |
| FLUX.2 dev | [GGUF](https://huggingface.co/city96/FLUX.2-dev-gguf/tree/main) | `--diffusion-model` | Required for dev |
| FLUX.2 VAE | [Safetensors](https://huggingface.co/black-forest-labs/FLUX.2-dev/tree/main) | `--vae` | Choose one compatible VAE |
| FLUX.2 small decoder | [Safetensors](https://huggingface.co/black-forest-labs/FLUX.2-small-decoder/tree/main) | `--vae` | Alternative VAE |
| Mistral Small 3.2 24B | [GGUF](https://huggingface.co/unsloth/Mistral-Small-3.2-24B-Instruct-2506-GGUF/tree/main) | `--llm` | Required for dev |

### Flux.2 klein 4B / Flux.2 klein base 4B

| Component | Weights and downloads | CLI option | Requirement |
| --- | --- | --- | --- |
| FLUX.2 Klein 4B | [Safetensors](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B)<br>[GGUF](https://huggingface.co/leejet/FLUX.2-klein-4B-GGUF/tree/main) | `--diffusion-model` | Choose Klein or Klein Base |
| FLUX.2 Klein Base 4B | [Safetensors](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B)<br>[GGUF](https://huggingface.co/leejet/FLUX.2-klein-base-4B-GGUF/tree/main) | `--diffusion-model` | Choose Klein or Klein Base |
| FLUX.2 VAE | [Safetensors](https://huggingface.co/black-forest-labs/FLUX.2-dev/tree/main) | `--vae` | Choose one compatible VAE |
| FLUX.2 small decoder | [Safetensors](https://huggingface.co/black-forest-labs/FLUX.2-small-decoder/tree/main) | `--vae` | Alternative VAE |
| Qwen3 4B | [Safetensors](https://huggingface.co/Comfy-Org/flux2-klein-4B/tree/main/split_files/text_encoders)<br>[GGUF](https://huggingface.co/unsloth/Qwen3-4B-GGUF/tree/main) | `--llm` | Required for 4B variants |

### Flux.2 klein 9B / Flux.2 klein base 9B

| Component | Weights and downloads | CLI option | Requirement |
| --- | --- | --- | --- |
| FLUX.2 Klein 9B | [Safetensors](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B)<br>[GGUF](https://huggingface.co/leejet/FLUX.2-klein-9B-GGUF/tree/main) | `--diffusion-model` | Choose Klein or Klein Base |
| FLUX.2 Klein Base 9B | [Safetensors](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B)<br>[GGUF](https://huggingface.co/leejet/FLUX.2-klein-base-9B-GGUF/tree/main) | `--diffusion-model` | Choose Klein or Klein Base |
| FLUX.2 VAE | [Safetensors](https://huggingface.co/black-forest-labs/FLUX.2-dev/tree/main) | `--vae` | Required for these examples |
| Qwen3 8B | [Safetensors](https://huggingface.co/Comfy-Org/flux2-klein-9B/tree/main/split_files/text_encoders)<br>[GGUF](https://huggingface.co/unsloth/Qwen3-8B-GGUF/tree/main) | `--llm` | Required for 9B variants |

## Usage

### Web UI

Follow the [Web UI guide](../../examples/server/README.md#web-ui) to start the
server, then select the recipe matching your weights. Fill the component slots
below and click **Load models**.
Use the files and compatibility requirements in [Model files](#model-files).

| Recipe | Component slots |
| --- | --- |
| FLUX.2 dev (`flux2-dev`) | `diffusion_model`, `llm`, `vae`, `tae` |
| FLUX.2 Klein 4B (`flux2-klein-4b`) | `diffusion_model`, `llm`, `vae`, `tae` |
| FLUX.2 Klein Base 4B (`flux2-klein-base-4b`) | `diffusion_model`, `llm`, `vae`, `tae` |
| FLUX.2 Klein 9B (`flux2-klein-9b`) | `diffusion_model`, `llm`, `vae`, `tae` |
| FLUX.2 Klein Base 9B (`flux2-klein-base-9b`) | `diffusion_model`, `llm`, `vae`, `tae` |

Slot IDs correspond to CLI component options: `diffusion_model` uses
`--diffusion-model`, `llm` uses `--llm`, and `model` uses `-m` / `--model`.
Select optional components when required by your checkpoint or task.

### DGL

| Example | Description |
| --- | --- |
| [Dev: image editing](../dgl/flux2/flux2-dev-edit.dgl) | Edit a reference image. |
| [Klein 4B: text to image](../dgl/flux2/flux2-klein-4b-txt2img.dgl) | Distilled 4B checkpoint. |
| [Klein 4B: image editing](../dgl/flux2/flux2-klein-4b-edit.dgl) | Distilled 4B checkpoint. |
| [Klein Base 4B: text to image](../dgl/flux2/flux2-klein-base-4b-txt2img.dgl) | Base 4B checkpoint. |
| [Klein 9B: text to image](../dgl/flux2/flux2-klein-9b-txt2img.dgl) | Distilled 9B checkpoint. |
| [Klein 9B: image editing](../dgl/flux2/flux2-klein-9b-edit.dgl) | Distilled 9B checkpoint. |
| [Klein Base 9B: text to image](../dgl/flux2/flux2-klein-base-9b-txt2img.dgl) | Base 9B checkpoint. |

#### Steppe latent upscaling

[Steppe-Flux.2](https://huggingface.co/TensorForger/Steppe-Flux.2) upscales
FLUX.2 latents 2x in one network pass, without a second sampling pass. It works
for every model that uses the FLUX.2 VAE (FLUX.2 dev and klein). Load it with
`load_latent_upscaler` and run `upscale_latent` on a diffusion latent (the
output of `sample` or `vae_to_dit_latents`), then decode with the FLUX.2 VAE.
Only the distilled `1step` checkpoints are supported; `python GetModelWeight.py
--models flux2` downloads them with the VAE.

```
upscaler = load_latent_upscaler("steppe_flux_2_200M_1step.safetensors", family = "flux2")
bigger = upscale_latent(upscaler, latent, hff = 0.9, guidance = 1.0, seed = 0, tile_size = 128)
```

`hff`, `guidance`, `seed`, `tile_size` and `tile_overlap` work as for the
[Wan 2.1 upscaler](wan.md#steppe-latent-upscaling); a tile cell is 8 pixels.
On the command line use `--upscale-tile-size`, `--steppe-hff`, `--steppe-guidance`
and `--steppe-seed`.
The CLI upscale mode runs the whole chain for an image:

```powershell
.\bin\Release\sd-cli.exe -M upscale --upscale-model steppe_flux_2_200M_1step.safetensors --vae flux2-vae.safetensors -i input.png -o output.png
```

| Example | Description |
| --- | --- |
| [Image 2x upscale](../dgl/flux2/steppe-flux2-image-upscale.dgl) | Encode an image, upscale the latent, decode. |

#### Run a script

Edit paths, prompts and settings in the script's `var` block, then run from
the build directory. Paths inside the script resolve from the working directory.

**Windows (PowerShell)**

```powershell
.\bin\Release\sd-cli.exe -M dgl --script ..\docs\dgl\flux2\flux2-dev-edit.dgl
```

**Linux/macOS**

```sh
./bin/sd-cli -M dgl --script ../docs/dgl/flux2/flux2-dev-edit.dgl
```

Choose another script from the table to run a different task. Add `--check`
to validate syntax and types without loading weights. See the
[shared run instructions](../dgl/README.md#run-an-example) for build paths
and the server's file-access rules.

### Legacy CLI

CLI examples use the [shared path and shell conventions](README.md#example-conventions).

#### Flux.2-dev

**Windows (PowerShell)**

```powershell
.\bin\Release\sd-cli.exe `
  --diffusion-model ..\models\diffusion_models\flux2-dev-Q4_K_S.gguf `
  --vae ..\models\vae\flux2_ae.safetensors `
  --llm ..\models\text_encoders\Mistral-Small-3.2-24B-Instruct-2506-Q4_K_M.gguf `
  -r .\kontext_input.png `
  -p "change 'flux.cpp' to 'flux2-dev.cpp'" `
  --cfg-scale 1.0 `
  --sampling-method euler `
  --offload-to-cpu `
  -v
```

**Linux/macOS**

```sh
./bin/sd-cli \
  --diffusion-model ../models/diffusion_models/flux2-dev-Q4_K_S.gguf \
  --vae ../models/vae/flux2_ae.safetensors \
  --llm ../models/text_encoders/Mistral-Small-3.2-24B-Instruct-2506-Q4_K_M.gguf \
  -r ./kontext_input.png \
  -p "change 'flux.cpp' to 'flux2-dev.cpp'" \
  --cfg-scale 1.0 \
  --sampling-method euler \
  --offload-to-cpu \
  -v
```

<img alt="flux2 example" src="../../assets/flux2/example.png" />

#### Flux.2 klein 4B / Flux.2 klein base 4B

**Windows (PowerShell)**

```powershell
.\bin\Release\sd-cli.exe `
  --diffusion-model ..\models\diffusion_models\flux-2-klein-4b.safetensors `
  --vae ..\models\vae\flux2_ae.safetensors `
  --llm ..\models\text_encoders\qwen_3_4b.safetensors `
  -p "a lovely cat" `
  --cfg-scale 1.0 `
  --steps 4 `
  --offload-to-cpu `
  -v
```

**Linux/macOS**

```sh
./bin/sd-cli \
  --diffusion-model ../models/diffusion_models/flux-2-klein-4b.safetensors \
  --vae ../models/vae/flux2_ae.safetensors \
  --llm ../models/text_encoders/qwen_3_4b.safetensors \
  -p "a lovely cat" \
  --cfg-scale 1.0 \
  --steps 4 \
  --offload-to-cpu \
  -v
```

<img alt="flux2-klein-4b" src="../../assets/flux2/flux2-klein-4b.png" />

**Windows (PowerShell)**

```powershell
.\bin\Release\sd-cli.exe `
  --diffusion-model ..\models\diffusion_models\flux-2-klein-4b.safetensors `
  --vae ..\models\vae\flux2_ae.safetensors `
  --llm ..\models\text_encoders\qwen_3_4b.safetensors `
  -r .\kontext_input.png `
  -p "change 'flux.cpp' to 'klein.cpp'" `
  --cfg-scale 1.0 `
  --sampling-method euler `
  --steps 4 `
  --offload-to-cpu `
  -v
```

**Linux/macOS**

```sh
./bin/sd-cli \
  --diffusion-model ../models/diffusion_models/flux-2-klein-4b.safetensors \
  --vae ../models/vae/flux2_ae.safetensors \
  --llm ../models/text_encoders/qwen_3_4b.safetensors \
  -r ./kontext_input.png \
  -p "change 'flux.cpp' to 'klein.cpp'" \
  --cfg-scale 1.0 \
  --sampling-method euler \
  --steps 4 \
  --offload-to-cpu \
  -v
```

<img alt="flux2-klein-4b-edit" src="../../assets/flux2/flux2-klein-4b-edit.png" />

**Windows (PowerShell)**

```powershell
.\bin\Release\sd-cli.exe `
  --diffusion-model ..\models\diffusion_models\flux-2-klein-base-4b.safetensors `
  --vae ..\models\vae\flux2_ae.safetensors `
  --llm ..\models\text_encoders\qwen_3_4b.safetensors `
  -p "a lovely cat" `
  --cfg-scale 4.0 `
  --steps 20 `
  --offload-to-cpu `
  -v
```

**Linux/macOS**

```sh
./bin/sd-cli \
  --diffusion-model ../models/diffusion_models/flux-2-klein-base-4b.safetensors \
  --vae ../models/vae/flux2_ae.safetensors \
  --llm ../models/text_encoders/qwen_3_4b.safetensors \
  -p "a lovely cat" \
  --cfg-scale 4.0 \
  --steps 20 \
  --offload-to-cpu \
  -v
```

<img alt="flux2-klein-base-4b" src="../../assets/flux2/flux2-klein-base-4b.png" />

#### Flux.2 klein 9B / Flux.2 klein base 9B

**Windows (PowerShell)**

```powershell
.\bin\Release\sd-cli.exe `
  --diffusion-model ..\models\diffusion_models\flux-2-klein-9b.safetensors `
  --vae ..\models\vae\flux2_ae.safetensors `
  --llm ..\models\text_encoders\qwen_3_8b.safetensors `
  -p "a lovely cat" `
  --cfg-scale 1.0 `
  --steps 4 `
  --offload-to-cpu `
  -v
```

**Linux/macOS**

```sh
./bin/sd-cli \
  --diffusion-model ../models/diffusion_models/flux-2-klein-9b.safetensors \
  --vae ../models/vae/flux2_ae.safetensors \
  --llm ../models/text_encoders/qwen_3_8b.safetensors \
  -p "a lovely cat" \
  --cfg-scale 1.0 \
  --steps 4 \
  --offload-to-cpu \
  -v
```

<img alt="flux2-klein-9b" src="../../assets/flux2/flux2-klein-9b.png" />

**Windows (PowerShell)**

```powershell
.\bin\Release\sd-cli.exe `
  --diffusion-model ..\models\diffusion_models\flux-2-klein-9b.safetensors `
  --vae ..\models\vae\flux2_ae.safetensors `
  --llm ..\models\text_encoders\qwen_3_8b.safetensors `
  -r .\kontext_input.png `
  -p "change 'flux.cpp' to 'klein.cpp'" `
  --cfg-scale 1.0 `
  --sampling-method euler `
  --steps 4 `
  --offload-to-cpu `
  -v
```

**Linux/macOS**

```sh
./bin/sd-cli \
  --diffusion-model ../models/diffusion_models/flux-2-klein-9b.safetensors \
  --vae ../models/vae/flux2_ae.safetensors \
  --llm ../models/text_encoders/qwen_3_8b.safetensors \
  -r ./kontext_input.png \
  -p "change 'flux.cpp' to 'klein.cpp'" \
  --cfg-scale 1.0 \
  --sampling-method euler \
  --steps 4 \
  --offload-to-cpu \
  -v
```

<img alt="flux2-klein-9b-edit" src="../../assets/flux2/flux2-klein-9b-edit.png" />

**Windows (PowerShell)**

```powershell
.\bin\Release\sd-cli.exe `
  --diffusion-model ..\models\diffusion_models\flux-2-klein-base-9b.safetensors `
  --vae ..\models\vae\flux2_ae.safetensors `
  --llm ..\models\text_encoders\qwen_3_8b.safetensors `
  -p "a lovely cat" `
  --cfg-scale 4.0 `
  --steps 20 `
  --offload-to-cpu `
  -v
```

**Linux/macOS**

```sh
./bin/sd-cli \
  --diffusion-model ../models/diffusion_models/flux-2-klein-base-9b.safetensors \
  --vae ../models/vae/flux2_ae.safetensors \
  --llm ../models/text_encoders/qwen_3_8b.safetensors \
  -p "a lovely cat" \
  --cfg-scale 4.0 \
  --steps 20 \
  --offload-to-cpu \
  -v
```

<img alt="flux2-klein-base-9b" src="../../assets/flux2/flux2-klein-base-9b.png" />
