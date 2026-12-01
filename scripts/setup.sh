#!/usr/bin/env bash
# One-time setup: installs pinned MuseTalk v1.5, GFPGAN v1.4, Qwen3-TTS, face_alignment weights,
# and isolated Python virtualenvs with SHA-256 checksum verification.
set -euo pipefail

DEST="${DIGITAL_TWIN_HOME:-$HOME/.local/share/digital_twin}"
MUSETALK_COMMIT="2536eaf06b85f775d8e04b7fd81bf6699155a58d"

mkdir -p "$DEST/hf_cache" "$DEST/torch_cache/hub/checkpoints"

for cmd in uv ffmpeg git curl sha256sum; do
  command -v "$cmd" >/dev/null 2>&1 || { echo "Error: '$cmd' is required."; exit 1; }
done

verify_sha256() {
  local file="$1"
  local expected="$2"
  local actual
  actual="$(sha256sum "$file" | awk '{print $1}')"
  if [ "$actual" != "$expected" ]; then
    echo "ERROR: SHA-256 mismatch for $file" >&2
    echo "  expected: $expected" >&2
    echo "  actual  : $actual" >&2
    rm -f "$file"
    exit 1
  fi
  echo "  [OK] SHA-256 verified: $(basename "$file")"
}

download_verified() {
  local url="$1"
  local out="$2"
  local sha="$3"
  if [ ! -f "$out" ]; then
    echo "Downloading $(basename "$out")..."
    curl -L -f --retry 3 -o "$out" "$url"
  fi
  verify_sha256 "$out" "$sha"
}

echo "Installing digital twin runtime into: $DEST"

# 1. MuseTalk + GFPGAN virtualenv (pinned major ranges tested on Python 3.12 + CUDA)
if [ ! -d "$DEST/digital_twin_musetalk" ]; then
  uv venv --python 3.12 "$DEST/digital_twin_musetalk"
  uv pip install --python "$DEST/digital_twin_musetalk/bin/python" \
    "torch>=2.5" "torchvision>=0.20" "torchaudio>=2.5" \
    "diffusers>=0.30,<1.0" "transformers>=4.48,<5.0" "accelerate>=1.0,<2.0" \
    "huggingface-hub>=0.28,<1.0" "einops>=0.8,<1.0" "omegaconf>=2.3,<3.0" \
    "opencv-python-headless>=4.10" "pillow>=10.0" "soundfile>=0.12" "librosa>=0.10" \
    "face-alignment>=1.4,<2.0" "spandrel>=0.4,<1.0" "tqdm>=4.66" "gdown>=5.2"
fi

# 2. Qwen3-TTS virtualenv
if [ ! -d "$DEST/digital_twin_tts" ]; then
  uv venv --python 3.12 "$DEST/digital_twin_tts"
  uv pip install --python "$DEST/digital_twin_tts/bin/python" \
    "torch>=2.5" "torchaudio>=2.5" \
    "transformers>=4.48,<5.0" "huggingface-hub>=0.28,<1.0" \
    "qwen-tts==0.1.1" "soundfile>=0.12" "numpy>=1.26"
fi

# 3. Clone MuseTalk at a pinned, tested commit
if [ ! -d "$DEST/MuseTalk" ]; then
  git clone https://github.com/TMElyralab/MuseTalk.git "$DEST/MuseTalk"
  git -C "$DEST/MuseTalk" checkout "$MUSETALK_COMMIT"
fi

# Resolve HuggingFace CLI (supports both huggingface-cli and hf)
if [ -x "$DEST/digital_twin_musetalk/bin/huggingface-cli" ]; then
  HF_CLI="$DEST/digital_twin_musetalk/bin/huggingface-cli"
elif [ -x "$DEST/digital_twin_musetalk/bin/hf" ]; then
  HF_CLI="$DEST/digital_twin_musetalk/bin/hf"
else
  echo "Error: neither huggingface-cli nor hf found in $DEST/digital_twin_musetalk/bin" >&2
  exit 1
fi
export HF_HOME="$DEST/hf_cache"

# 4. Download MuseTalk v1.5, SD-VAE, Whisper, BiSeNet, GFPGAN v1.4, and face_alignment weights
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

# BiSeNet face parsing weights (verified via SHA-256)
BISENET_PTH="$DEST/MuseTalk/models/face-parse-bisent/79999_iter.pth"
if [ ! -f "$BISENET_PTH" ]; then
  "$DEST/digital_twin_musetalk/bin/gdown" --id 154JgKpzCPW82qINcVieuPH3fZ2e0P812 -O "$BISENET_PTH"
fi
verify_sha256 "$BISENET_PTH" "468e13ca13a9b43cc0881a9f99083a430e9c0a38abd935431d1c28ee94b26567"

download_verified \
  "https://download.pytorch.org/models/resnet18-5c106cde.pth" \
  "$DEST/MuseTalk/models/face-parse-bisent/resnet18-5c106cde.pth" \
  "5c106cde386e87d4033832f2996f5493238eda96ccf559d1d62760c4de0613f8"

download_verified \
  "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/GFPGANv1.4.pth" \
  "$DEST/MuseTalk/models/gfpgan/GFPGANv1.4.pth" \
  "e2cd4703ab14f4d01fd1383a8a8b266f9a5833dacee8e6a79d3bf21a1b6be5ad"

# Pre-fetch face_alignment (s3fd + 2DFAN4) so offline/sandboxed runs work out of the box
download_verified \
  "https://www.adrianbulat.com/downloads/python-fan/s3fd-619a316812.pth" \
  "$DEST/torch_cache/hub/checkpoints/s3fd-619a316812.pth" \
  "619a31681264d3f7f7fc7a16a42cbbe8b23f31a256f75a366e5a1bcd59b33543"

download_verified \
  "https://www.adrianbulat.com/downloads/python-fan/2DFAN4-11f355bf06.pth.tar" \
  "$DEST/torch_cache/hub/checkpoints/2DFAN4-11f355bf06.pth.tar" \
  "11f355bf0693120222f5955ce3f9dc8fb5763ebb30a47d7906e509490d32e4aa"

# 5. Pre-fetch Qwen3-TTS weights
"$HF_CLI" download Qwen/Qwen3-TTS-12Hz-1.7B-Base

echo ""
echo "Setup complete! Runtime stored in: $DEST"
echo "Run 'python3 $(dirname "$0")/twin.py doctor' to verify your environment."
