---
name: digital-twin
description: Generate realistic local talking-head digital twin videos on an NVIDIA GPU (>= 8 GB VRAM) from a real voice recording or multilingual text script via voice cloning. Combines RNNoise + EBU R128 audio cleaning, Qwen3-TTS cross-lingual synthesis, MuseTalk v1.5 lip-sync, and deterministic GFPGAN v1.4 lower-face sharpening. Use when asked to create a talking-head video, lip-sync an avatar or base clip to audio, dub a speaker into another language with their cloned voice, or sharpen lip-sync mouth and beard details.
license: MIT
compatibility: Requires Linux, NVIDIA GPU (>= 8 GB VRAM), ffmpeg, ffprobe, git, curl, uv, and ~21 GB disk space for local model weights.
metadata:
  author: onertipaday
  version: "1.0.0"
  repository: https://github.com/onertipaday/digital-twin-skill
---

# Digital Twin Video Pipeline

Local, GPU-accelerated talking-head video generation that preserves real upper-face expressions, eye blinks, glasses, and lighting while lip-syncing the lower face to either **a real voice recording** or **a cloned voice in another language** (e.g. Italian, English, French, Spanish, German).

## Architecture & Paths

This skill keeps portable scripts in `<skill_dir>/scripts/` and stores personal media and model weights strictly locally:

| Component | Default Location | Override Env Var |
|---|---|---|
| Skill scripts | `<skill_dir>/scripts/` | — |
| Personal templates & voice reference | `~/.config/digital-twin/` | `DIGITAL_TWIN_CONFIG` |
| Models & Python virtualenvs (~21 GB) | `~/.local/share/digital_twin/` | `DIGITAL_TWIN_HOME` |

Layout under `$DIGITAL_TWIN_CONFIG`:
- `templates.json` — registered base video clips (auto-managed via `twin.py add-template`)
- `voice_ref/ref.wav` + `voice_ref/ref.txt` — clean 10–15 s 24 kHz mono voice clip + exact transcript (only needed for `--script` TTS mode)
- `cache/<template>/` — auto-generated 25 fps normalized video and cached face landmarks (`coords.pkl`, `lm5pt.npy`)

## Prerequisites Check

1. Run the built-in health check first:
   ```bash
   python3 <skill_dir>/scripts/twin.py doctor
   ```
2. If models or virtualenvs are missing, run the one-time installer (pinned versions + SHA-256 verified downloads):
   ```bash
   bash <skill_dir>/scripts/setup.sh
   ```
3. If no template is registered yet, ask the user for a clean talking-head clip (30–90 s, eye-level camera, steady lighting, hands out of frame) and register it automatically:
   ```bash
   python3 <skill_dir>/scripts/twin.py add-template office_vertical --video /path/to/clip.mp4
   ```
4. View registered templates anytime:
   ```bash
   python3 <skill_dir>/scripts/twin.py list
   ```

## End-to-End Workflow

### Mode A: Real voice recording (highest quality, recommended)
Best for authentic cadence and domain-specific, scientific, or Latin terms.

1. Render directly from any audio recording (`.m4a`, `.wav`, `.mp3`, `.ogg`):
   ```bash
   python3 <skill_dir>/scripts/twin.py render \
     --template <template_name> \
     --audio /path/to/recording.m4a \
     --out /path/to/output.mp4
   ```
   This automatically runs:
   - 90 Hz high-pass + native neural **RNNoise** (`librnnoise.so.0`, falls back to `ffmpeg afftdn`)
   - Leading/trailing silence trim + two-pass linear EBU R128 loudness normalization (`-16 LUFS`, `-1.5 dBTP`)
   - **MuseTalk v1.5** (fp16) lip-sync with smooth ping-pong/boomerang looping when audio exceeds template duration
   - Deterministic **GFPGAN v1.4** (`float32`, `randomize_noise=False`, `alpha=0.90`, LAB skin-tone matching) blended strictly inside a feathered lower-face FFHQ mask (`y > 278` so eyes and glasses stay 100% original pixels)
   - H.264 High `yuv420p` (`CRF 17`) + AAC 48 kHz stereo 192 kbps + `+faststart`

2. Pass `--no-sharpen` for a faster draft preview (~4 min on 8 GB VRAM) before running the full GFPGAN pass (+3 min).

### Mode B: Text script / cross-lingual dubbing (Qwen3-TTS)
Best for dubbing a speaker into another language or producing rapid script drafts.

1. **Prepare TTS-friendly text:**
   - Spell out years and ordinals in target-language words (e.g. `twenty twenty-six`, `September tenth`) to avoid source-language digit bleed-through.
   - Spell tricky acronyms phonetically if needed (e.g. `Vee Ar Tee`, `Ess Oh Eye`).
   - Keep sentences clear; the worker chunks automatically (~230 chars per chunk).

2. **Synthesize audio BEFORE lip-sync** (so pronunciation fixes don't waste video render time):
   ```bash
   python3 <skill_dir>/scripts/twin.py synth \
     --script /path/to/script.txt \
     --lang English \
     --out /tmp/draft_voice.wav
   ```

3. **Mandatory Audio QA:**
   - **Audio-capable agents** (e.g. Antigravity/Gemini): read `/tmp/draft_voice.wav` and listen for slurred words, wrong-language numbers, or clipped endings.
   - **Text-only agents** (e.g. Claude Code, Codex, Cursor): run the built-in loudness + Whisper ASR diff check:
     ```bash
     python3 <skill_dir>/scripts/twin.py qa \
       --audio /tmp/draft_voice.wav \
       --script /path/to/script.txt \
       --lang en
     ```
     Fix phonetic spellings and re-synthesize until the transcript matches cleanly.

4. **Render video from the verified audio** (pass `--no-denoise --no-trim` since TTS audio is already clean):
   ```bash
   python3 <skill_dir>/scripts/twin.py render \
     --template <template_name> \
     --audio /tmp/draft_voice.wav \
     --no-denoise --no-trim \
     --out /path/to/output_en.mp4
   ```

## Mandatory Visual & Technical Verification

Run both checks before delivering the final `.mp4`:

1. **Verify streams & A/V sync:**
   ```bash
   ffprobe -v error -show_entries format=duration,size \
     -show_entries stream=codec_type,codec_name,width,height,r_frame_rate,sample_rate,channels,duration \
     -of default=noprint_wrappers=1 /path/to/output.mp4
   ```
   Confirm video and audio durations match within `<= 0.05 s`, pixel format is `yuv420p`, and audio is 48 kHz AAC.

2. **Inspect a 3x3 face contact sheet:**
   ```bash
   ffmpeg -y -v warning -i /path/to/output.mp4 \
     -vf "fps=1/6,scale=360:-2,tile=3x3" -frames:v 1 -update 1 /tmp/twin_check.jpg
   ```
   Check `/tmp/twin_check.jpg` for natural mouth motion, seamless jaw blending, crisp lip/facial-hair texture, and untouched eyes/glasses.

## Important Guardrails

- **Privacy:** Never commit personal base videos, voiceprints (`*.wav`, `*.m4a`), or cached landmarks into public repositories.
- **VRAM budget (8 GB GPUs):** Keep `--musetalk-batch 4` and `--gfpgan-batch 2` defaults to prevent CUDA OOM.
- **Troubleshooting:** Read `references/troubleshooting.md` for PyTorch 2.6+ scoped `weights_only=False`, Triton cache overrides, GFPGAN `float32`, offline HuggingFace snapshots, and phonetic TTS tips.
