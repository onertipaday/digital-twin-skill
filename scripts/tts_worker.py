"""Qwen3-TTS cross-lingual voice-cloning worker (Italian, English, etc.)."""
import argparse
import glob
import os
import re
import time
import numpy as np
import soundfile as sf
import torch


def find_local_qwen_snapshot(runtime_root: str) -> str:
    for root in [runtime_root, "/tmp"]:
        pattern = os.path.join(
            root,
            "hf_cache",
            "hub",
            "models--Qwen--Qwen3-TTS-12Hz-1.7B-Base",
            "snapshots",
            "*",
        )
        matches = sorted(glob.glob(pattern))
        if matches:
            return matches[-1]
    return "Qwen/Qwen3-TTS-12Hz-1.7B-Base"


def split_script_into_segments(text: str, max_chars: int = 230) -> list[tuple[str, float]]:
    """Split script by paragraphs and sentences into stable TTS chunks with natural pauses."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]
    segments: list[tuple[str, float]] = []
    for p_idx, para in enumerate(paragraphs):
        para = re.sub(r"\s+", " ", para)
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", para) if s.strip()]
        buf = ""
        for s in sents:
            if buf and len(buf) + 1 + len(s) > max_chars:
                segments.append((buf, 0.25))
                buf = s
            else:
                buf = f"{buf} {s}".strip() if buf else s
        if buf:
            pause = 0.30 if p_idx < len(paragraphs) - 1 else 0.25
            segments.append((buf, pause))
    return segments


def trim_silence(wav: np.ndarray, sr: int, top_db: float = 50.0, pad_sec: float = 0.12) -> np.ndarray:
    if wav.size == 0:
        return wav
    peak = np.max(np.abs(wav))
    if peak < 1e-6:
        return wav
    thresh = peak * (10.0 ** (-top_db / 20.0))
    idx = np.where(np.abs(wav) > thresh)[0]
    if idx.size == 0:
        return wav
    pad = int(sr * pad_sec)
    return wav[max(0, idx[0] - pad) : min(len(wav), idx[-1] + pad)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--script", required=True, help="Path to plain-text script file")
    parser.add_argument("--lang", default="English", help="Target language (English, Italian, French, ...)")
    parser.add_argument("--ref-audio", required=True, help="Reference voice WAV (10-15s clean)")
    parser.add_argument("--ref-text", required=True, help="Path to reference transcript TXT")
    parser.add_argument("--out", required=True, help="Output WAV path")
    parser.add_argument("--runtime-root", default=os.path.expanduser("~/.local/share/digital_twin"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.environ["HF_HOME"] = os.path.join(args.runtime_root, "hf_cache")
    model_path = find_local_qwen_snapshot(args.runtime_root)
    if os.path.isdir(model_path):
        os.environ["HF_HUB_OFFLINE"] = "1"

    from qwen_tts import Qwen3TTSModel

    t0 = time.time()
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    with open(args.script, "r", encoding="utf-8") as f:
        script_text = f.read()
    with open(args.ref_text, "r", encoding="utf-8") as f:
        ref_text = f.read().strip()

    segments = split_script_into_segments(script_text)
    print(f"Loading Qwen3-TTS from {model_path} ({len(segments)} segments, lang={args.lang})...", flush=True)
    model = Qwen3TTSModel.from_pretrained(
        model_path,
        device_map="cuda:0" if torch.cuda.is_available() else "cpu",
        dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        attn_implementation="sdpa",
    )

    voice_prompt = model.create_voice_clone_prompt(
        ref_audio=args.ref_audio,
        ref_text=ref_text,
    )

    parts = []
    sr_out = 24000
    for i, (text, pause_after) in enumerate(segments, start=1):
        print(f"[{i}/{len(segments)}] TTS ({args.lang}): {text[:75]}...", flush=True)
        wavs, sr = model.generate_voice_clone(
            text=text,
            language=args.lang,
            voice_clone_prompt=voice_prompt,
        )
        sr_out = sr
        seg = trim_silence(np.asarray(wavs[0], dtype=np.float32), sr)
        if i == 1:
            parts.append(np.zeros(int(sr * 0.22), dtype=np.float32))
        parts.append(seg)
        parts.append(np.zeros(int(sr * pause_after), dtype=np.float32))

    full = np.concatenate(parts)
    peak = np.max(np.abs(full))
    if peak > 0:
        full = full * (10.0 ** (-1.5 / 20.0) / peak)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    sf.write(args.out, full, sr_out, subtype="PCM_16")
    print(f"TTS DONE in {time.time() - t0:.1f}s -> {args.out} ({len(full)/sr_out:.2f}s @ {sr_out}Hz)", flush=True)


if __name__ == "__main__":
    main()
