"""Cross-agent audio QA: checks duration/loudness/clipping and runs local Whisper ASR vs target script."""
import argparse
import difflib
import os
import re
import subprocess
import numpy as np
import soundfile as sf


def audio_metrics(audio_path: str) -> dict:
    wav, sr = sf.read(audio_path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    peak_db = 20.0 * np.log10(max(peak, 1e-8))
    clipped = int(np.sum(np.abs(wav) >= 0.999))

    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", audio_path, "-af", "ebur128", "-f", "null", "-"],
        capture_output=True,
        text=True,
        check=True,
    )
    i_match = re.findall(r"I:\s*(-?[0-9.]+)\s*LUFS", proc.stderr)
    lra_match = re.findall(r"LRA:\s*(-?[0-9.]+)\s*LU", proc.stderr)
    return {
        "duration_sec": round(len(wav) / sr, 2),
        "sample_rate": sr,
        "peak_dbfs": round(peak_db, 2),
        "clipped_samples": clipped,
        "integrated_lufs": float(i_match[-1]) if i_match else None,
        "lra_lu": float(lra_match[-1]) if lra_match else None,
    }


def norm_words(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9àèéìòóùÀÈÉÌÒÓÙ']+", text.lower())


def transcribe_whisper(audio_path: str, lang: str | None, model_id: str, runtime_root: str) -> str | None:
    os.environ["HF_HOME"] = os.path.join(runtime_root, "hf_cache")
    try:
        import torch
        from transformers import pipeline
    except ImportError:
        return None

    device = 0 if torch.cuda.is_available() else -1
    dtype = torch.float16 if torch.cuda.is_available() else torch.float32
    try:
        asr = pipeline(
            "automatic-speech-recognition",
            model=model_id,
            device=device,
            dtype=dtype,
        )
    except Exception as exc:
        print(f"Whisper ASR unavailable ({exc}); skipping transcription diff.", flush=True)
        return None

    gen_kwargs = {"task": "transcribe"}
    if lang:
        gen_kwargs["language"] = lang
    res = asr(audio_path, return_timestamps=True, generate_kwargs=gen_kwargs)
    return res["text"].strip()


def main():
    p = argparse.ArgumentParser(description="Audio loudness + Whisper ASR QA against target script")
    p.add_argument("--audio", required=True)
    p.add_argument("--script", help="Optional target script file to diff against Whisper transcript")
    p.add_argument("--lang", help="ISO language code or name for Whisper (e.g. en, it)")
    p.add_argument("--model", default="openai/whisper-small", help="HuggingFace Whisper model for QA")
    p.add_argument("--runtime-root", default=os.path.expanduser("~/.local/share/digital_twin"))
    p.add_argument("--skip-asr", action="store_true")
    args = p.parse_args()

    m = audio_metrics(args.audio)
    print("Audio Metrics:")
    for k, v in m.items():
        print(f"  {k}: {v}")

    if args.skip_asr:
        return

    transcript = transcribe_whisper(args.audio, args.lang, args.model, args.runtime_root)
    if transcript is None:
        return

    print("\nWhisper Transcript:")
    print(f"  {transcript}")

    if args.script and os.path.exists(args.script):
        with open(args.script, "r", encoding="utf-8") as f:
            expected = f.read().strip()
        w_exp = norm_words(expected)
        w_got = norm_words(transcript)
        ratio = difflib.SequenceMatcher(None, w_exp, w_got).ratio()
        print(f"\nWord similarity vs script: {ratio * 100:.1f}%")
        diff = list(difflib.unified_diff(w_exp, w_got, fromfile="expected", tofile="heard", lineterm="", n=2))
        if diff:
            print("Word diffs (inspect for mispronunciations / wrong-language digits):")
            for line in diff[:60]:
                print("  " + line)
        else:
            print("Exact word match!")


if __name__ == "__main__":
    main()
