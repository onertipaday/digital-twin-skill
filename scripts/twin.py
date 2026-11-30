#!/usr/bin/env python3
"""Portable Digital Twin CLI: template library + RNNoise/Qwen3-TTS + MuseTalk v1.5 + GFPGAN v1.4."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(SCRIPT_DIR)


def resolve_config_dir() -> str:
    env_cfg = os.environ.get("DIGITAL_TWIN_CONFIG")
    if env_cfg:
        return os.path.expanduser(env_cfg)
    return os.path.expanduser("~/.config/digital-twin")


def resolve_runtime_root() -> str:
    env_root = os.environ.get("DIGITAL_TWIN_HOME")
    if env_root and os.path.isdir(os.path.join(os.path.expanduser(env_root), "MuseTalk")):
        return os.path.expanduser(env_root)
    persist = os.path.expanduser("~/.local/share/digital_twin")
    if os.path.isdir(os.path.join(persist, "MuseTalk")):
        return persist
    if os.path.isdir("/tmp/MuseTalk"):
        return "/tmp"
    return persist


def load_templates(cfg_dir: str) -> dict:
    tpath = os.path.join(cfg_dir, "templates.json")
    if not os.path.exists(tpath):
        sys.exit(
            f"No templates.json found at {tpath}.\n"
            f"Run: python3 {os.path.abspath(__file__)} init-config\n"
            f"Then edit {tpath} to point to your base video clip(s)."
        )
    with open(tpath, "r", encoding="utf-8") as f:
        return json.load(f)


def ensure_template_prepared(name: str, cfg: dict, cfg_dir: str) -> tuple[str, str, str]:
    src = os.path.expanduser(cfg["source"])
    if not os.path.isabs(src):
        src = os.path.normpath(os.path.join(cfg_dir, src))
    if not os.path.exists(src):
        raise FileNotFoundError(f"Template '{name}' source video not found: {src}")

    tdir = os.path.join(cfg_dir, "cache", name)
    os.makedirs(tdir, exist_ok=True)
    base_mp4 = os.path.join(tdir, "base_25fps.mp4")
    coords_pkl = os.path.join(tdir, "coords.pkl")
    lm5pt_npy = os.path.join(tdir, "lm5pt.npy")

    if not os.path.exists(base_mp4):
        w, h, fps = cfg["width"], cfg["height"], cfg.get("fps", 25)
        print(f"Preparing template '{name}' ({w}x{h} @ {fps}fps) from {os.path.basename(src)}...", flush=True)
        vf = f"scale={w}:{h}:force_original_aspect_ratio=decrease,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,fps={fps}"
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "warning",
                "-i", src,
                "-an", "-vf", vf,
                "-c:v", "libx264", "-preset", "medium", "-crf", "16",
                "-pix_fmt", "yuv420p",
                base_mp4,
            ],
            check=True,
        )
    return base_mp4, coords_pkl, lm5pt_npy


def cmd_init_config(_args):
    cfg_dir = resolve_config_dir()
    os.makedirs(os.path.join(cfg_dir, "voice_ref"), exist_ok=True)
    os.makedirs(os.path.join(cfg_dir, "cache"), exist_ok=True)
    dst = os.path.join(cfg_dir, "templates.json")
    example = os.path.join(REPO_DIR, "references", "templates.example.json")
    if os.path.exists(dst):
        print(f"Config already exists: {dst}")
    else:
        shutil.copy2(example, dst)
        print(f"Initialized config at: {dst}")
    print(f"Voice reference folder: {os.path.join(cfg_dir, 'voice_ref')} (place ref.wav + ref.txt here for TTS mode)")


def cmd_list(_args):
    cfg_dir = resolve_config_dir()
    runtime = resolve_runtime_root()
    print(f"Config dir  : {cfg_dir}")
    print(f"Runtime root: {runtime} ({'OK' if os.path.isdir(os.path.join(runtime, 'MuseTalk')) else 'MISSING - run scripts/setup.sh'})")
    ref_wav = os.path.join(cfg_dir, "voice_ref", "ref.wav")
    print(f"Voice ref   : {ref_wav} ({'OK' if os.path.exists(ref_wav) else 'not set'})")
    templates = load_templates(cfg_dir)
    print("\nAvailable templates:")
    for name, cfg in templates.items():
        cached = os.path.exists(os.path.join(cfg_dir, "cache", name, "base_25fps.mp4"))
        tag = "[cached]" if cached else "[on-demand]"
        print(f"  - {name:20s} {tag:11s} {cfg['description']} ({cfg.get('duration_sec', '?')}s)")


def cmd_synth(args):
    cfg_dir = resolve_config_dir()
    runtime = resolve_runtime_root()
    tts_py = os.path.join(runtime, "digital_twin_tts", "bin", "python")
    musetalk_py = os.path.join(runtime, "digital_twin_musetalk", "bin", "python")
    if not os.path.exists(tts_py):
        sys.exit(f"TTS venv not found at {tts_py}. Run scripts/setup.sh first.")

    ref_wav = args.ref_audio or os.path.join(cfg_dir, "voice_ref", "ref.wav")
    ref_txt = args.ref_text or os.path.join(cfg_dir, "voice_ref", "ref.txt")
    if not os.path.exists(ref_wav) or not os.path.exists(ref_txt):
        sys.exit(f"Voice reference missing. Place ref.wav and ref.txt in {os.path.join(cfg_dir, 'voice_ref')} or pass --ref-audio/--ref-text.")

    with tempfile.TemporaryDirectory(prefix="twin_tts_") as work:
        raw_tts = os.path.join(work, "tts_raw.wav")
        subprocess.run(
            [
                tts_py,
                os.path.join(SCRIPT_DIR, "tts_worker.py"),
                "--script", os.path.abspath(args.script),
                "--lang", args.lang,
                "--ref-audio", os.path.abspath(ref_wav),
                "--ref-text", os.path.abspath(ref_txt),
                "--out", raw_tts,
                "--runtime-root", runtime,
                "--seed", str(args.seed),
            ],
            check=True,
        )
        subprocess.run(
            [
                musetalk_py,
                os.path.join(SCRIPT_DIR, "audio_utils.py"),
                "--in", raw_tts,
                "--out", os.path.abspath(args.out),
                "--no-denoise",
                "--no-trim",
                "--lufs", str(args.lufs),
            ],
            check=True,
        )


def cmd_qa(args):
    runtime = resolve_runtime_root()
    musetalk_py = os.path.join(runtime, "digital_twin_musetalk", "bin", "python")
    py = musetalk_py if os.path.exists(musetalk_py) else sys.executable
    cmd = [
        py,
        os.path.join(SCRIPT_DIR, "whisper_qa.py"),
        "--audio", os.path.abspath(args.audio),
        "--runtime-root", runtime,
        "--model", args.model,
    ]
    if args.script:
        cmd += ["--script", os.path.abspath(args.script)]
    if args.lang:
        cmd += ["--lang", args.lang]
    if args.skip_asr:
        cmd.append("--skip-asr")
    subprocess.run(cmd, check=True)


def cmd_render(args):
    cfg_dir = resolve_config_dir()
    templates = load_templates(cfg_dir)
    if args.template not in templates:
        sys.exit(f"Unknown template '{args.template}'. Run 'twin.py list' to see available templates.")

    runtime = resolve_runtime_root()
    musetalk_py = os.path.join(runtime, "digital_twin_musetalk", "bin", "python")
    tts_py = os.path.join(runtime, "digital_twin_tts", "bin", "python")
    if not os.path.exists(musetalk_py):
        sys.exit(f"MuseTalk venv not found at {musetalk_py}. Run scripts/setup.sh first.")

    base_mp4, coords_pkl, lm5pt_npy = ensure_template_prepared(args.template, templates[args.template], cfg_dir)

    with tempfile.TemporaryDirectory(prefix="twin_run_") as work:
        clean_wav = os.path.join(work, "audio_clean.wav")
        if args.audio:
            cmd = [
                musetalk_py,
                os.path.join(SCRIPT_DIR, "audio_utils.py"),
                "--in", os.path.abspath(args.audio),
                "--out", clean_wav,
                "--lufs", str(args.lufs),
            ]
            if args.no_denoise:
                cmd.append("--no-denoise")
            if args.no_trim:
                cmd.append("--no-trim")
            subprocess.run(cmd, check=True)
        else:
            if not os.path.exists(tts_py):
                sys.exit(f"TTS venv not found at {tts_py}. Run scripts/setup.sh first.")
            ref_wav = args.ref_audio or os.path.join(cfg_dir, "voice_ref", "ref.wav")
            ref_txt = args.ref_text or os.path.join(cfg_dir, "voice_ref", "ref.txt")
            raw_tts = os.path.join(work, "tts_raw.wav")
            subprocess.run(
                [
                    tts_py,
                    os.path.join(SCRIPT_DIR, "tts_worker.py"),
                    "--script", os.path.abspath(args.script),
                    "--lang", args.lang,
                    "--ref-audio", os.path.abspath(ref_wav),
                    "--ref-text", os.path.abspath(ref_txt),
                    "--out", raw_tts,
                    "--runtime-root", runtime,
                    "--seed", str(args.seed),
                ],
                check=True,
            )
            subprocess.run(
                [
                    musetalk_py,
                    os.path.join(SCRIPT_DIR, "audio_utils.py"),
                    "--in", raw_tts,
                    "--out", clean_wav,
                    "--no-denoise",
                    "--no-trim",
                    "--lufs", str(args.lufs),
                ],
                check=True,
            )

        lipsync_mp4 = os.path.join(work, "lipsync_only.mp4")
        subprocess.run(
            [
                musetalk_py,
                os.path.join(SCRIPT_DIR, "musetalk_worker.py"),
                "--base-video", base_mp4,
                "--audio", clean_wav,
                "--coords-cache", coords_pkl,
                "--out", lipsync_mp4,
                "--runtime-root", runtime,
                "--batch-size", str(args.musetalk_batch),
            ],
            check=True,
        )

        final_vid_only = lipsync_mp4
        if not args.no_sharpen:
            sharp_mp4 = os.path.join(work, "lipsync_sharpened.mp4")
            subprocess.run(
                [
                    musetalk_py,
                    os.path.join(SCRIPT_DIR, "gfpgan_worker.py"),
                    "--in", lipsync_mp4,
                    "--base-video", base_mp4,
                    "--lm5pt-cache", lm5pt_npy,
                    "--out", sharp_mp4,
                    "--runtime-root", runtime,
                    "--alpha", str(args.sharpen_alpha),
                    "--batch-size", str(args.gfpgan_batch),
                ],
                check=True,
            )
            final_vid_only = sharp_mp4

        out_path = os.path.abspath(args.out)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "warning",
                "-i", final_vid_only,
                "-i", clean_wav,
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "copy",
                "-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2",
                "-movflags", "+faststart", "-shortest",
                out_path,
            ],
            check=True,
        )
        print(f"\nREADY -> {out_path}", flush=True)


def main():
    p = argparse.ArgumentParser(description="Local Digital Twin video generator")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("init-config", help="Initialize ~/.config/digital-twin/templates.json").set_defaults(func=cmd_init_config)
    sub.add_parser("list", help="Show runtime status and available video templates").set_defaults(func=cmd_list)

    s = sub.add_parser("synth", help="Synthesize voice audio from a text script (for QA before rendering)")
    s.add_argument("--script", "-s", required=True)
    s.add_argument("--lang", default="English")
    s.add_argument("--ref-audio")
    s.add_argument("--ref-text")
    s.add_argument("--out", "-o", required=True)
    s.add_argument("--lufs", type=float, default=-16.0)
    s.add_argument("--seed", type=int, default=42)
    s.set_defaults(func=cmd_synth)

    q = sub.add_parser("qa", help="Inspect audio loudness/clipping and run Whisper ASR diff vs script")
    q.add_argument("--audio", "-a", required=True)
    q.add_argument("--script", "-s")
    q.add_argument("--lang")
    q.add_argument("--model", default="openai/whisper-small")
    q.add_argument("--skip-asr", action="store_true")
    q.set_defaults(func=cmd_qa)

    r = sub.add_parser("render", help="Render a digital twin video from audio or text script")
    r.add_argument("--template", "-t", required=True)
    src_grp = r.add_mutually_exclusive_group(required=True)
    src_grp.add_argument("--audio", "-a", help="Real voice recording (.m4a/.wav/.mp3/.ogg) or verified TTS WAV")
    src_grp.add_argument("--script", "-s", help="Plain-text script to synthesize via Qwen3-TTS")
    r.add_argument("--lang", default="English")
    r.add_argument("--ref-audio")
    r.add_argument("--ref-text")
    r.add_argument("--out", "-o", required=True)
    r.add_argument("--no-denoise", action="store_true")
    r.add_argument("--no-trim", action="store_true")
    r.add_argument("--no-sharpen", action="store_true")
    r.add_argument("--sharpen-alpha", type=float, default=0.90)
    r.add_argument("--lufs", type=float, default=-16.0)
    r.add_argument("--musetalk-batch", type=int, default=4)
    r.add_argument("--gfpgan-batch", type=int, default=2)
    r.add_argument("--seed", type=int, default=42)
    r.set_defaults(func=cmd_render)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
