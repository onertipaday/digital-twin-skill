"""MuseTalk v1.5 lip-sync worker with cached per-template landmarks and seamless boomerang looping."""
import argparse
import os
import pickle
import subprocess
import sys
import time

os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton_cache")
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import cv2
import numpy as np
import torch
from tqdm import tqdm

FPS = 25
EXTRA_MARGIN = 10
LEFT_CHEEK_WIDTH = 90
RIGHT_CHEEK_WIDTH = 90


def boomerang_index(i: int, n: int) -> int:
    """Ping-pong frame index in [0, n-1] without repeating endpoints."""
    if n <= 1:
        return 0
    period = 2 * (n - 1)
    m = i % period
    return m if m < n else period - m


def extract_smoothed_bboxes(video_path: str, cache_path: str, device: str) -> list[tuple[int, int, int, int]]:
    if os.path.exists(cache_path):
        print(f"Loading cached MuseTalk face coords: {cache_path}", flush=True)
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    import face_alignment

    fa = face_alignment.FaceAlignment(
        face_alignment.LandmarksType.TWO_D,
        device=device,
        flip_input=False,
    )
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = 0.5 if max(W, H) >= 1200 else 1.0
    print(f"Extracting 68-pt landmarks for {total} template frames ({W}x{H}, scale={scale})...", flush=True)

    raw_coords = []
    last_valid = None
    for _ in tqdm(range(total), desc="Landmarks"):
        ret, frame = cap.read()
        if not ret:
            break
        inp = cv2.resize(frame, (int(W * scale), int(H * scale)), interpolation=cv2.INTER_AREA) if scale != 1.0 else frame
        preds = fa.get_landmarks(cv2.cvtColor(inp, cv2.COLOR_BGR2RGB))
        if preds is None or len(preds) == 0:
            raw_coords.append(last_valid)
            continue
        lm = max(preds, key=lambda p: (p[:, 0].max() - p[:, 0].min()) * (p[:, 1].max() - p[:, 1].min())) / scale
        half_y = lm[29, 1]
        half_d = np.max(lm[:, 1]) - half_y
        x1 = max(0.0, float(np.min(lm[:, 0])))
        y1 = max(0.0, float(half_y - half_d))
        x2 = min(float(W), float(np.max(lm[:, 0])))
        y2 = min(float(H), float(np.max(lm[:, 1])))
        last_valid = (x1, y1, x2, y2)
        raw_coords.append(last_valid)
    cap.release()

    first_valid = next((c for c in raw_coords if c is not None), None)
    if first_valid is None:
        raise RuntimeError(
            f"No face detected in any frame of {video_path}. "
            "Check that the template clip clearly shows a front-facing head."
        )
    arr = np.array([first_valid if c is None else c for c in raw_coords], dtype=np.float64)
    kernel = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float64)
    pad = np.pad(arr, ((2, 2), (0, 0)), mode="edge")
    smooth = sum(w * pad[k : k + len(arr)] for k, w in enumerate(kernel))
    coords = [(int(round(r[0])), int(round(r[1])), int(round(r[2])), int(round(r[3]))) for r in smooth]

    os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
    with open(cache_path, "wb") as f:
        pickle.dump(coords, f)
    del fa
    torch.cuda.empty_cache()
    return coords


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-video", required=True, help="Normalized 25fps template MP4")
    parser.add_argument("--audio", required=True, help="Clean audio WAV")
    parser.add_argument("--coords-cache", required=True, help="Per-template face coords PKL")
    parser.add_argument("--out", required=True, help="Output silent lip-synced MP4")
    parser.add_argument("--runtime-root", default=os.path.expanduser("~/.local/share/digital_twin"))
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    musetalk_dir = os.path.join(args.runtime_root, "MuseTalk")
    os.environ["TORCH_HOME"] = os.path.join(args.runtime_root, "torch_cache")
    os.chdir(musetalk_dir)
    sys.path.insert(0, musetalk_dir)

    from transformers import WhisperModel
    from musetalk.utils.utils import load_all_model
    from musetalk.utils.audio_processor import AudioProcessor
    from musetalk.utils.face_parsing import FaceParsing
    from musetalk.utils.blending import get_image

    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"MuseTalk v1.5 on {device} | base={os.path.basename(args.base_video)}", flush=True)

    coords = extract_smoothed_bboxes(args.base_video, args.coords_cache, "cuda" if torch.cuda.is_available() else "cpu")

    cap = cv2.VideoCapture(args.base_video)
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_base = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    vae, unet, pe = load_all_model(
        unet_model_path="./models/musetalkV15/unet.pth",
        vae_type="sd-vae",
        unet_config="./models/musetalkV15/musetalk.json",
        device=device,
    )
    timesteps = torch.tensor([0], device=device)
    pe = pe.half().to(device)
    vae.vae = vae.vae.half().to(device)
    unet.model = unet.model.half().to(device)
    weight_dtype = unet.model.dtype

    audio_processor = AudioProcessor(feature_extractor_path="./models/whisper")
    whisper = WhisperModel.from_pretrained("./models/whisper").to(device=device, dtype=weight_dtype).eval()
    whisper.requires_grad_(False)
    whisper_input_features, librosa_length = audio_processor.get_audio_feature(args.audio)
    whisper_chunks = audio_processor.get_whisper_chunk(
        whisper_input_features,
        device,
        weight_dtype,
        whisper,
        librosa_length,
        fps=FPS,
        audio_padding_length_left=2,
        audio_padding_length_right=2,
    )
    del whisper
    torch.cuda.empty_cache()

    num_out_frames = len(whisper_chunks)
    print(f"Audio requires {num_out_frames} frames @ {FPS}fps ({num_out_frames/FPS:.2f}s); template has {n_base} frames.", flush=True)

    needed_max = min(n_base, num_out_frames)
    cap = cv2.VideoCapture(args.base_video)
    input_latent_list = []
    for idx in tqdm(range(needed_max), desc="VAE Encode"):
        ret, frame = cap.read()
        if not ret:
            break
        x1, y1, x2, y2 = coords[min(idx, len(coords) - 1)]
        y2_m = min(y2 + EXTRA_MARGIN, H)
        if x2 <= x1 or y2_m <= y1:
            raise RuntimeError(f"Invalid face bounding box {(x1, y1, x2, y2_m)} at frame {idx}")
        crop = cv2.resize(frame[y1:y2_m, x1:x2], (256, 256), interpolation=cv2.INTER_LANCZOS4)
        input_latent_list.append(vae.get_latents_for_unet(crop).cpu())
    cap.release()
    n_avail = len(input_latent_list)

    res_faces_list = []
    num_batches = int(np.ceil(float(num_out_frames) / args.batch_size))
    for b in tqdm(range(num_batches), desc="LipSync UNet"):
        s = b * args.batch_size
        e = min(num_out_frames, s + args.batch_size)
        w_batch = whisper_chunks[s:e].to(device=device, dtype=weight_dtype)
        l_batch = torch.cat([input_latent_list[boomerang_index(i, n_avail)] for i in range(s, e)], dim=0)
        l_batch = l_batch.to(device=device, dtype=weight_dtype)
        pred_latents = unet.model(l_batch, timesteps, encoder_hidden_states=pe(w_batch)).sample
        for rf in vae.decode_latents(pred_latents):
            res_faces_list.append(rf.astype(np.uint8))

    del unet, vae, pe, whisper_chunks, input_latent_list
    torch.cuda.empty_cache()

    # PyTorch 2.6+ defaults torch.load to weights_only=True, which rejects legacy .tar BiSeNet/ResNet18 weights.
    # Restrict weights_only=False strictly to the two SHA-256-verified face-parsing checkpoints.
    _ALLOWED_LEGACY_CKPTS = {"resnet18-5c106cde.pth", "79999_iter.pth"}
    _orig_load = torch.load

    def _scoped_legacy_load(f, *a, **kw):
        fname = os.path.basename(str(f)) if isinstance(f, (str, os.PathLike)) else ""
        if fname in _ALLOWED_LEGACY_CKPTS:
            kw.setdefault("weights_only", False)
        return _orig_load(f, *a, **kw)

    torch.load = _scoped_legacy_load
    try:
        fp = FaceParsing(left_cheek_width=LEFT_CHEEK_WIDTH, right_cheek_width=RIGHT_CHEEK_WIDTH)
    finally:
        torch.load = _orig_load

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    ffmpeg_cmd = [
        "ffmpeg", "-y", "-v", "warning",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "bgr24", "-r", str(FPS),
        "-i", "-",
        "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "17",
        "-pix_fmt", "yuv420p",
        args.out,
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)

    cap = cv2.VideoCapture(args.base_video)
    base_jpegs: list[bytes] = []
    need_boomerang = num_out_frames > n_avail

    for i in tqdm(range(num_out_frames), desc="Blend & Encode"):
        bidx = boomerang_index(i, n_avail)
        if i < n_avail:
            ret, ori_frame = cap.read()
            if not ret:
                raise RuntimeError(f"Unexpected EOF at frame {i}")
            if need_boomerang:
                _, enc = cv2.imencode(".jpg", ori_frame, [cv2.IMWRITE_JPEG_QUALITY, 96])
                base_jpegs.append(enc.tobytes())
        else:
            ori_frame = cv2.imdecode(np.frombuffer(base_jpegs[bidx], dtype=np.uint8), cv2.IMREAD_COLOR)

        x1, y1, x2, y2 = coords[min(bidx, len(coords) - 1)]
        y2_m = min(y2 + EXTRA_MARGIN, H)
        res_face = cv2.resize(res_faces_list[i], (x2 - x1, y2_m - y1), interpolation=cv2.INTER_LANCZOS4)
        combined = get_image(ori_frame, res_face, [x1, y1, x2, y2_m], mode="jaw", fp=fp)
        proc.stdin.write(combined.tobytes())

    cap.release()
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg exited with code {rc}")
    print(f"MuseTalk DONE in {time.time() - t0:.1f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
