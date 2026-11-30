# Troubleshooting & Technical Notes

Hard-won fixes baked into `scripts/` (and useful when debugging new environments):

## 1. PyTorch 2.6+ `weights_only=True` error in BiSeNet / ResNet18
MuseTalk's `FaceParsing` loads legacy `.pth` checkpoints (`resnet18-5c106cde.pth`, `79999_iter.pth`) using bare `torch.load(...)`. On PyTorch >= 2.6 this raises `RuntimeError: Cannot use weights_only=True with files saved in the legacy .tar format`.
- **Handled automatically** in `scripts/musetalk_worker.py` by temporarily wrapping `torch.load` with `weights_only=False` only during `FaceParsing(...)` initialization.

## 2. `face_alignment` Triton read-only cache error in sandboxes
`face_alignment` triggers `torch.compile` by default, which tries to write to `~/.triton` and fails in sandboxed environments (`OSError: [Errno 30] Read-only file system`).
- **Handled automatically** in `musetalk_worker.py` and `gfpgan_worker.py` via:
  ```python
  os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton_cache")
  os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
  ```

## 3. GFPGAN `bfloat16` stride error & temporal flicker
- Running `spandrel`'s `GFPGANv1Clean` in `bfloat16` can fail on `feat.view(...)` with non-contiguous cuDNN layouts (`RuntimeError: view size is not compatible with input tensor's size and stride`). Use **`float32`** instead.
- StyleGAN2's default `randomize_noise=True` injects fresh random noise per frame, causing shimmer on facial hair and skin pores. Always pass **`randomize_noise=False`** and `return_rgb=False`.
- Blend strictly inside a feathered FFHQ lower-face mask (`y > 278`) with LAB mean color matching so eyes, glasses frames, and skin tone stay identical to the base video.

## 4. Offline Qwen3-TTS fails on HuggingFace repo IDs
Even when `Qwen/Qwen3-TTS-12Hz-1.7B-Base` is cached locally, `transformers`' `fix_mistral_regex=True` calls `huggingface_hub.model_info()` when given a repo ID, failing under `HF_HUB_OFFLINE=1`.
- **Handled automatically** in `scripts/tts_worker.py` by resolving and passing the local snapshot directory path (`hf_cache/hub/models--Qwen--Qwen3-TTS-12Hz-1.7B-Base/snapshots/<hash>`).

## 5. Cross-lingual TTS pronunciation tips (e.g., Italian voice -> English)
- Spell out years (`twenty twenty-six`), ordinals (`September tenth`), and acronyms (`Vee Ar Tee`, `Ess Oh Eye`) in target-language words; otherwise digits can bleed through in the reference speaker's native language.
- Split long paragraphs into ~150–230 character chunks for steady prosody and zero end-of-sentence truncation.
- For Latin species names or rare proper nouns, adjust phonetic spelling after running `twin.py qa` (or listening directly).

## 6. Audio background hum after loudness normalization
Quiet microphone recordings (`~-30 LUFS`) amplified to `-16 LUFS` expose room/laptop fan noise.
- `scripts/audio_utils.py` uses a 90 Hz high-pass filter + native **`/usr/lib64/librnnoise.so.0`** (via `ctypes` at 48 kHz) + two-pass linear EBU R128 `loudnorm`, cleanly removing steady office fan noise without metallic artifacts.

## 7. VRAM tuning (8 GB GPUs)
- MuseTalk v1.5 (fp16): `--musetalk-batch 4` fits comfortably in ~4.5 GB VRAM.
- GFPGAN v1.4 (fp32): `--gfpgan-batch 2` fits comfortably in ~3.5 GB VRAM.
- On 16–24 GB GPUs you can raise `--musetalk-batch 8` and `--gfpgan-batch 4` for faster throughput.
