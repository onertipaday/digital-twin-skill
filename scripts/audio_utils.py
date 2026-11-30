"""Audio cleaning: 90 Hz high-pass, native RNNoise neural denoising, silence trim, and 2-pass linear EBU R128 loudnorm."""
import argparse
import ctypes
import json
import os
import re
import subprocess
import tempfile
import numpy as np
import soundfile as sf

RNNOISE_CANDIDATES = [
    "/usr/lib64/librnnoise.so.0",
    "/usr/lib/x86_64-linux-gnu/librnnoise.so.0",
    "/usr/lib/librnnoise.so.0",
]


def _find_rnnoise() -> str | None:
    for path in RNNOISE_CANDIDATES:
        if os.path.exists(path):
            return path
    return None


def rnnoise_denoise_wav(in_wav: str, out_wav: str) -> bool:
    lib_path = _find_rnnoise()
    if lib_path is None:
        return False

    wav, sr = sf.read(in_wav, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    assert sr == 48000, f"RNNoise requires 48kHz input, got {sr}"

    lib = ctypes.CDLL(lib_path)
    lib.rnnoise_create.argtypes = [ctypes.c_void_p]
    lib.rnnoise_create.restype = ctypes.c_void_p
    lib.rnnoise_destroy.argtypes = [ctypes.c_void_p]
    lib.rnnoise_process_frame.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.rnnoise_process_frame.restype = ctypes.c_float

    st = lib.rnnoise_create(None)
    frame = 480
    pad = (-len(wav)) % frame
    x = np.concatenate([wav, np.zeros(pad, dtype=np.float32)]) * 32768.0
    out = np.zeros_like(x)
    for i in range(0, len(x), frame):
        inp_buf = np.ascontiguousarray(x[i : i + frame], dtype=np.float32)
        out_buf = np.zeros(frame, dtype=np.float32)
        lib.rnnoise_process_frame(
            st,
            out_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            inp_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        out[i : i + frame] = out_buf
    lib.rnnoise_destroy(st)

    out = np.clip(out[: len(wav)] / 32768.0, -1.0, 1.0)
    sf.write(out_wav, out, sr, subtype="PCM_16")
    return True


def trim_leading_trailing_silence(
    in_wav: str,
    out_wav: str,
    thresh_db: float = -42.0,
    pad_start: float = 0.22,
    pad_end: float = 0.25,
) -> float:
    wav, sr = sf.read(in_wav, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    win = int(sr * 0.05)
    n_win = len(wav) // win
    if n_win == 0:
        sf.write(out_wav, wav, sr, subtype="PCM_16")
        return len(wav) / sr
    rms = np.sqrt(np.mean(wav[: n_win * win].reshape(n_win, win) ** 2, axis=1))
    db = 20.0 * np.log10(np.maximum(rms, 1e-8))
    active = np.where(db > thresh_db)[0]
    if active.size == 0:
        sf.write(out_wav, wav, sr, subtype="PCM_16")
        return len(wav) / sr
    start = max(0, int((active[0] * 0.05 - pad_start) * sr))
    end = min(len(wav), int(((active[-1] + 1) * 0.05 + pad_end) * sr))
    trimmed = wav[start:end]
    sf.write(out_wav, trimmed, sr, subtype="PCM_16")
    return len(trimmed) / sr


def two_pass_loudnorm(in_wav: str, out_wav: str, target_lufs: float = -16.0, target_tp: float = -1.5):
    proc = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-i", in_wav,
            "-af", f"loudnorm=I={target_lufs}:TP={target_tp}:LRA=8:print_format=json",
            "-f", "null", "-",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", proc.stderr, re.DOTALL)
    if not m:
        raise RuntimeError("Failed to parse loudnorm stats")
    stats = json.loads(m.group(0))
    dur = sf.info(in_wav).duration
    fade_out_start = max(0.0, dur - 0.18)
    af = (
        f"loudnorm=I={target_lufs}:TP={target_tp}:LRA=8:"
        f"measured_I={stats['input_i']}:measured_TP={stats['input_tp']}:"
        f"measured_LRA={stats['input_lra']}:measured_thresh={stats['input_thresh']}:"
        f"offset={stats['target_offset']}:linear=true,"
        f"afade=t=in:st=0:d=0.04,afade=t=out:st={fade_out_start:.3f}:d=0.18"
    )
    subprocess.run(
        ["ffmpeg", "-y", "-v", "warning", "-i", in_wav, "-af", af, "-ar", "48000", "-ac", "1", out_wav],
        check=True,
    )


def clean_audio(
    in_path: str,
    out_wav: str,
    denoise: bool = True,
    trim: bool = True,
    target_lufs: float = -16.0,
) -> float:
    with tempfile.TemporaryDirectory(prefix="twin_audio_") as tmp:
        hp_wav = os.path.join(tmp, "hp.wav")
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "warning", "-i", in_path,
                "-vn", "-af", "highpass=f=90", "-ar", "48000", "-ac", "1", hp_wav,
            ],
            check=True,
        )
        cur = hp_wav
        if denoise:
            dn_wav = os.path.join(tmp, "rnnoise.wav")
            if rnnoise_denoise_wav(cur, dn_wav):
                print("Applied native RNNoise neural speech denoising.", flush=True)
                cur = dn_wav
            else:
                aff_wav = os.path.join(tmp, "afftdn.wav")
                subprocess.run(
                    ["ffmpeg", "-y", "-v", "warning", "-i", cur, "-af", "afftdn=nr=16:nf=-32:tn=1", aff_wav],
                    check=True,
                )
                print("librnnoise.so.0 not found; fell back to ffmpeg afftdn.", flush=True)
                cur = aff_wav

        if trim:
            tr_wav = os.path.join(tmp, "trimmed.wav")
            trim_leading_trailing_silence(cur, tr_wav)
            cur = tr_wav

        os.makedirs(os.path.dirname(os.path.abspath(out_wav)), exist_ok=True)
        two_pass_loudnorm(cur, out_wav, target_lufs=target_lufs)
        return sf.info(out_wav).duration


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="inp", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--no-denoise", action="store_true")
    p.add_argument("--no-trim", action="store_true")
    p.add_argument("--lufs", type=float, default=-16.0)
    args = p.parse_args()
    dur = clean_audio(args.inp, args.out, denoise=not args.no_denoise, trim=not args.no_trim, target_lufs=args.lufs)
    print(f"Cleaned audio -> {args.out} ({dur:.2f}s @ 48kHz, {args.lufs} LUFS)", flush=True)


if __name__ == "__main__":
    main()
