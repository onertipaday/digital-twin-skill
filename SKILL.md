---
name: digital-twin
description: Generate realistic local talking-head digital twin videos on an NVIDIA GPU (>= 8 GB VRAM) from either a real voice recording or a multilingual text script (voice cloning). Combines RNNoise + EBU R128 audio cleaning, Qwen3-TTS cross-lingual synthesis, MuseTalk v1.5 lip-sync, and deterministic GFPGAN v1.4 mouth/beard sharpening. Works across Antigravity, Claude Code, and OpenAI Codex.
---

# Digital Twin Video Pipeline

Local, GPU-accelerated talking-head video generation that preserves real upper-face expressions, eye blinks, glasses, and lighting while lip-syncing the lower face to either **a real voice recording** or **a cloned voice in another language** (e.g. Italian, English).

## Architecture & Paths

This skill separates portable code (this directory) from local user data and large model weights:

| Component | Default Location | Override Env Var |
|---|---|---|
| Skill scripts | `<skill_dir>/scripts/` | — |
| Personal templates & voice reference | `~/.config/digital-twin/` | `DIGITAL_TWIN_CONFIG` |
| Models & Python virtualenvs (~21 GB) | `~/.local/share/digital_twin/` | `DIGITAL_TWIN_HOME` |

Required layout under `$DIGITAL_TWIN_CONFIG`:
- `templates.json` — map of template names to local source video paths (see `references/templates.example.json`)
- `voice_ref/ref.wav` + `voice_ref/ref.txt` — clean 10–15 s 24 kHz mono voice sample + exact transcript (only needed for `--script` TTS mode)
- `cache/<template>/` — auto-generated 25 fps normalized video and cached face landmarks (`coords.pkl`, `lm5pt.npy`)

## Prerequisites Check

Before rendering, verify the environment:

```bash
python3 <skill_dir>/scripts/twin.py list
```

If the runtime or models are missing, run the one-time installer (requires internet & `uv`):

```bash
bash <skill_dir>/scripts/setup.sh
```

If `~/.config/digital-twin/templates.json` does not exist yet, initialize it:

```bash
python3 <skill_dir>/scripts/twin.py init-config
```

Then ask the user for at least one base talking-head video clip (30–90 s, eye-level camera, steady lighting, hands out of frame) to register in `templates.json`.

## End-to-End Workflow

### Mode A: Real voice recording (highest quality, recommended)
Best for authentic pronunciation of domain/scientific/Latin terms.

1. Run the unified CLI:
   ```bash
   python3 <skill_dir>/scripts/twin.py render \
     --template <template_name> \
     --audio /path/to/recording.m4a \
     --out /path/to/output.mp4
   ```
   This automatically applies:
   - High-pass filter (90 Hz) + native neural **RNNoise** (`librnnoise.so.0`, falls back to `afftdn`)
   - Leading/trailing silence trim + two-pass linear EBU R128 loudness normalization (`-16 LUFS`, `-1.5 dBTP`)
   - **MuseTalk v1.5** (fp16) lip-sync with seamless boomerang looping when audio exceeds template length
   - Deterministic **GFPGAN v1.4** (`float32`, `randomize_noise=False`, `alpha=0.90`, LAB skin-tone matched) blended strictly into a feathered lower-face FFHQ mask (`y > 278` so eyes and glasses remain untouched)
   - H.264 High `yuv420p` (`CRF 17`) + AAC 48 kHz stereo 192 kbps + `+faststart`

2. Use `--no-sharpen` for a fast ~4 min draft preview before running the full GFPGAN pass (+3 min).

### Mode B: Text script / cross-lingual dubbing (Qwen3-TTS)
Best for translating an existing talk into another language (e.g. English dub from an Italian voice reference) or quick drafts.

1. **Prepare TTS-friendly text first.** Before synthesizing cross-lingually:
   - Spell out years and ordinals in target-language words (e.g. `twenty twenty-six`, `September tenth`) to prevent source-language digit bleed-through.
   - Spell tricky acronyms phonetically if needed (e.g. `Vee Ar Tee`, `Ess Oh Eye`).
   - Keep sentences clear and under ~230 characters per chunk (the worker splits automatically).

2. **Synthesize and QA the audio BEFORE lip-sync** (saves GPU time if a word needs tweaking):
   ```bash
   python3 <skill_dir>/scripts/twin.py synth \
     --script /path/to/script.txt \
     --lang English \
     --out /tmp/draft_voice.wav
   ```

3. **Mandatory Audio QA step:**
   - **If your agent supports listening to audio natively** (e.g. Antigravity/Gemini): read `/tmp/draft_voice.wav` and listen for slurred words, wrong-language digits, or clipped endings.
   - **If your agent is text-only** (e.g. Claude Code, Codex): run the built-in Whisper + loudness QA script:
     ```bash
     python3 <skill_dir>/scripts/twin.py qa \
       --audio /tmp/draft_voice.wav \
       --script /path/to/script.txt \
       --lang en
     ```
     Compare the ASR transcript against the target script and fix phonetic spellings until clean.

4. **Render video from the verified audio** (pass `--no-denoise --no-trim` since TTS audio is already clean):
   ```bash
   python3 <skill_dir>/scripts/twin.py render \
     --template <template_name> \
     --audio /tmp/draft_voice.wav \
     --no-denoise --no-trim \
     --out /path/to/output_en.mp4
   ```

## Mandatory Visual & Technical Verification

After every render, run these checks before handing the video to the user:

1. **Verify streams & A/V duration sync:**
   ```bash
   ffprobe -v error -show_entries format=duration,size \
     -show_entries stream=codec_type,codec_name,width,height,r_frame_rate,sample_rate,channels,duration \
     -of default=noprint_wrappers=1 /path/to/output.mp4
   ```
   Confirm video and audio durations match within `<= 0.05 s`, pixel format is `yuv420p`, and audio is 48 kHz AAC.

2. **Generate and inspect a 3x3 face contact sheet:**
   ```bash
   ffmpeg -y -v warning -i /path/to/output.mp4 \
     -vf "fps=1/6,scale=360:-2,tile=3x3" -frames:v 1 -update 1 /tmp/twin_check.jpg
   ```
   Inspect `/tmp/twin_check.jpg` to verify:
   - Natural mouth opening/closing across timeline
   - Clean lower-face blend (no box seam, no color shift)
   - Crisp lip/facial-hair texture with eyes and glasses untouched

## Important Guardrails

- **Privacy:** Never commit personal base videos, voiceprints (`*.wav`, `*.m4a`), or cached landmarks into public repositories.
- **VRAM budget (8 GB GPUs):** Keep `--musetalk-batch 4` and `--gfpgan-batch 2` defaults to avoid CUDA OOM.
- **Sandbox/runtime quirks:** See `references/troubleshooting.md` for PyTorch 2.6+ `weights_only=False`, `TORCH_COMPILE_DISABLE=1`, `TRITON_CACHE_DIR`, offline HuggingFace snapshot paths, and Linux PipeWire per-app mute checks.
