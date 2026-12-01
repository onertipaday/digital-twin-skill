<p align="center">
  <img src="assets/logo.png" alt="Digital Twin Logo" width="128" height="128">
</p>

# digital-twin-skill

A cross-agent [Agent Skill](https://agentskills.io) (compatible with **Antigravity**, **Claude Code**, **OpenAI Codex**, **Cursor**, **GitHub Copilot**, and **Agensi.io**) and standalone CLI for generating realistic local talking-head digital twin videos on consumer NVIDIA GPUs (tested on 8 GB RTX A2000).

## Features

- **Real voice or multilingual dubbing:** Drive lip-sync from either your own voice recording (cleaned via native `librnnoise.so.0` + two-pass EBU R128 `-16 LUFS` normalization) or cross-lingual **Qwen3-TTS** voice cloning (e.g. dubbing an Italian speaker into English).
- **Reusable template library:** Register multiple seasonal/outfit/format base clips (9:16 vertical for LinkedIn/Shorts, 16:9 landscape for YouTube/talks) with one command (`twin.py add-template`). Landmarks are extracted once and cached per template; longer audio automatically uses smooth ping-pong/boomerang looping.
- **Crisp lower-face detail:** **MuseTalk v1.5** (fp16) lip-sync followed by deterministic **GFPGAN v1.4** (`float32`, `randomize_noise=False`, LAB skin-tone matching) blended strictly inside a feathered lower-face FFHQ mask so eyes, glasses, and upper face stay 100% original pixels.
- **Reproducible & verified setup:** Pinned dependency ranges, pinned MuseTalk commit, SHA-256 verification on all direct weight downloads, and a built-in `twin.py doctor` health check.
- **Built-in cross-agent QA:** `twin.py qa` runs ffmpeg loudness/clipping checks + local Whisper ASR transcription diff so text-only agents can catch TTS mispronunciations before rendering.

## Requirements

- Linux with an NVIDIA GPU (`>= 8 GB VRAM`, CUDA drivers)
- `ffmpeg` / `ffprobe`, `git`, `curl`, `sha256sum`, and [`uv`](https://docs.astral.sh/uv/)
- Optional (recommended): `librnnoise.so.0` (usually already installed on Fedora/Ubuntu via OBS/PipeWire/Shotcut; falls back to `ffmpeg afftdn` if absent)

## Installation

### 1. Install as an Agent Skill

Clone once and symlink into whichever agents you use (`git pull` keeps all of them updated):

```bash
git clone https://github.com/onertipaday/digital-twin-skill.git ~/projects/digital-twin-skill

# Shared Agent Skills standard (Antigravity / Codex)
mkdir -p ~/.agents/skills
ln -s ~/projects/digital-twin-skill ~/.agents/skills/digital-twin

# Claude Code
mkdir -p ~/.claude/skills
ln -s ~/projects/digital-twin-skill ~/.claude/skills/digital-twin

# OpenAI Codex
mkdir -p ~/.codex/skills
ln -s ~/projects/digital-twin-skill ~/.codex/skills/digital-twin
```

### 2. Install models & Python environments (~21 GB total)

Weights and virtualenvs are stored in `~/.local/share/digital_twin` by default (override with `DIGITAL_TWIN_HOME`):

```bash
bash ~/projects/digital-twin-skill/scripts/setup.sh
python3 ~/projects/digital-twin-skill/scripts/twin.py doctor
```

### 3. Register your base video template(s) (stays local, never committed)

```bash
python3 ~/projects/digital-twin-skill/scripts/twin.py add-template office_vertical \
  --video /path/to/your_talking_head.mp4 \
  --description "Vertical 9:16 office clip"
```

For TTS/dubbing mode, place a clean 10–15 s 24 kHz mono clip at `~/.config/digital-twin/voice_ref/ref.wav` and its exact transcript at `~/.config/digital-twin/voice_ref/ref.txt`.

## CLI Usage

```bash
# Check environment, GPU, weights, and config
python3 scripts/twin.py doctor

# List registered templates and cache status
python3 scripts/twin.py list

# Render from your own voice recording (auto RNNoise + -16 LUFS + MuseTalk + GFPGAN)
python3 scripts/twin.py render \
  --template office_vertical \
  --audio recording.m4a \
  --out final.mp4

# Synthesize & QA an English dub from a text script, then render
python3 scripts/twin.py synth --script script_en.txt --lang English --out /tmp/dub_en.wav
python3 scripts/twin.py qa --audio /tmp/dub_en.wav --script script_en.txt --lang en
python3 scripts/twin.py render \
  --template office_landscape \
  --audio /tmp/dub_en.wav \
  --no-denoise --no-trim \
  --out final_en.mp4

# Fast draft (skip GFPGAN sharpening)
python3 scripts/twin.py render -t office_vertical -a recording.m4a --no-sharpen -o draft.mp4
```

## Packaging for Agensi.io

Build a clean `dist/digital-twin.zip` (root folder `digital-twin/` matching `SKILL.md`'s `name`):

```bash
bash scripts/package_agensi.sh
```

## Privacy Note

Never commit your personal videos, voice recordings, or cached landmarks to a public repository. `.gitignore` blocks all media/model extensions by default, and personal config lives outside the repo in `~/.config/digital-twin/`.

## License

MIT — see [LICENSE](LICENSE). Third-party models downloaded by `setup.sh` (MuseTalk, SD-VAE, Whisper, BiSeNet, GFPGAN, Qwen3-TTS) are subject to their respective upstream licenses.
