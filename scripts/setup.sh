#!/usr/bin/env bash
# One-time setup: installs MuseTalk v1.5, GFPGAN v1.4, Qwen3-TTS, and isolated Python virtualenvs.
set -euo pipefail

DEST="${DIGITAL_TWIN_HOME:-$HOME/.local/share/digital_twin}"
mkdir -p "$DEST/hf_cache" "$DEST/torch_cache"

command -v uv >/dev/null 2>&1 || { echo "Error: 'uv' is required (https://docs.astral.sh/uv/)"; exit 1; }
command -v ffmpeg >/dev/null 2>&1 || { echo "Error: 'ffmpeg' is required"; exit 1; }
command -v git >/dev/null 2>&1 || { echo "Error: 'git' is required"; exit 1; }

echo "Installing digital twin runtime into: $DEST"

# 1. MuseTalk + GFPGAN virtualenv
if [ ! -d "$DEST/digital_twin_musetalk" ]; then
  uv venv --python 3.12 "$DEST/digital_twin_musetalk"
  uv pip install --python "$DEST/digital_twin_musetalk/bin/python" \
    torch torchvision torchaudio \
    diffusers transformers accelerate einops \
    opencv-python-headless pillow soundfile librosa \
    face-alignment spandrel tqdm huggingface-hub gdown omegaconf
fi

# 2. Qwen3-TTS virtualenv
if [ ! -d "$DEST/digital_twin_tts" ]; then
  uv venv --python 3.12 "$DEST/digital_twin_tts"
  uv pip install --python "$DEST/digital_twin_tts/bin/python" \
    torch torchaudio qwen-tts soundfile numpy
fi

# 3. Clone MuseTalk repository
if [ ! -d "$DEST/MuseTalk" ]; then
  git clone --depth 1 https://github.com/TMElyralab/MuseTalk.git "$DEST/MuseTalk"
fi

# 4. Download MuseTalk v1.5, SD-VAE, Whisper, BiSeNet, and GFPGAN v1.4 weights
HF_CLI="$DEST/digital_twin_musetalk/bin/huggingface-cli"
export HF_HOME="$DEST/hf_cache"
mkdir -p "$DEST/MuseTalk/models/musetalkV15" \
         "$DEST/MuseTalk/models/sd-vae" \
         "$DEST/MuseTalk/models/whisper" \
         "$DEST/MuseTalk/models/face-parse-bisent" \
         "$DEST/MuseTalk/models/gfpgan"

if [ ! -f "$DEST/MuseTalk/models/musetalkV15/unet.pth" ]; then
  "$HF_CLI" download TMElyralab/MuseTalk --local-dir "$DEST/MuseTalk/models" \
    --include "musetalkV15/musetalk.json" "musetalkV15/unet.pth"
fi
if [ ! -f "$DEST/MuseTalk/models/sd-vae/diffusion_pytorch_model.bin" ]; then
  "$HF_CLI" download stabilityai/sd-vae-ft-mse --local-dir "$DEST/MuseTalk/models/sd-vae" \
    --include "config.json" "diffusion_pytorch_model.bin"
fi
if [ ! -f "$DEST/MuseTalk/models/whisper/pytorch_model.bin" ]; then
  "$HF_CLI" download openai/whisper-tiny --local-dir "$DEST/MuseTalk/models/whisper" \
    --include "config.json" "pytorch_model.bin" "preprocessor_config.json"
fi
if [ ! -f "$DEST/MuseTalk/models/face-parse-bisent/79999_iter.pth" ]; then
  "$DEST/digital_twin_musetalk/bin/gdown" --id 154JgKpzCPW82qINcVieuPH3fZ2e0P812 \
    -O "$DEST/MuseTalk/models/face-parse-bisent/79999_iter.pth"
fi
if [ ! -f "$DEST/MuseTalk/models/face-parse-bisent/resnet18-5c106cde.pth" ]; then
  curl -L -f -o "$DEST/MuseTalk/models/face-parse-bisent/resnet18-5c106cde.pth" \
    https://download.pytorch.org/models/resnet18-5c106cde.pth
fi
if [ ! -f "$DEST/MuseTalk/models/gfpgan/GFPGANv1.4.pth" ]; then
  curl -L -f -o "$DEST/MuseTalk/models/gfpgan/GFPGANv1.4.pth" \
    https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/GFPGANv1.4.pth
fi

# 5. Pre-fetch Qwen3-TTS weights
"$HF_CLI" download Qwen/Qwen3-TTS-12Hz-1.7B-Base

echo ""
echo "Setup complete! Runtime stored in: $DEST"
echo "Next: python3 $(dirname "$0")/twin.py init-config"
