"""Deterministic GFPGAN v1.4 lower-face (mouth/mustache/chin) sharpening worker."""
import argparse
import os
import subprocess
import time

os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/triton_cache")
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")

import cv2
import numpy as np
import torch
from tqdm import tqdm
import spandrel

FFHQ_5PT_512 = np.array(
    [
        [192.98138, 239.94708],
        [318.90277, 240.19360],
        [256.63416, 314.01935],
        [201.26117, 371.41043],
        [313.08905, 371.15118],
    ],
    dtype=np.float32,
)


def boomerang_index(i: int, n: int) -> int:
    if n <= 1:
        return 0
    period = 2 * (n - 1)
    m = i % period
    return m if m < n else period - m


def gaussian_smooth_1d(arr: np.ndarray, sigma: float) -> np.ndarray:
    radius = max(1, int(round(3.0 * sigma)))
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    pad_spec = [(radius, radius)] + [(0, 0)] * (arr.ndim - 1)
    padded = np.pad(arr.astype(np.float64), pad_spec, mode="edge")
    out = sum(w * padded[i : i + len(arr)] for i, w in enumerate(k))
    return out.astype(np.float32)


def extract_5pt_from_68(lm68: np.ndarray) -> np.ndarray:
    return np.stack(
        [lm68[36:42].mean(axis=0), lm68[42:48].mean(axis=0), lm68[30], lm68[48], lm68[54]],
        axis=0,
    ).astype(np.float32)


def get_template_5pt_landmarks(base_video: str, cache_path: str, device: str) -> np.ndarray:
    if os.path.exists(cache_path):
        print(f"Loading cached 5-pt template landmarks: {cache_path}", flush=True)
        return np.load(cache_path)

    import face_alignment

    fa = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, device=device, flip_input=False)
    cap = cv2.VideoCapture(base_video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scale = 0.5 if max(W, H) >= 1200 else 1.0
    raw_pts = []
    last_valid = None

    for _ in tqdm(range(total), desc="Template 5-pt Landmarks"):
        ret, frame = cap.read()
        if not ret:
            break
        inp = cv2.resize(frame, (int(W * scale), int(H * scale)), interpolation=cv2.INTER_AREA) if scale != 1.0 else frame
        preds = fa.get_landmarks(cv2.cvtColor(inp, cv2.COLOR_BGR2RGB))
        if preds is None or len(preds) == 0:
            raw_pts.append(last_valid)
            continue
        lm = max(preds, key=lambda p: (p[:, 0].max() - p[:, 0].min()) * (p[:, 1].max() - p[:, 1].min())) / scale
        last_valid = extract_5pt_from_68(lm)
        raw_pts.append(last_valid)
    cap.release()

    first_valid = next((p for p in raw_pts if p is not None), None)
    if first_valid is None:
        raise RuntimeError(
            f"No face detected in any frame of {base_video}. "
            "Check that the template clip clearly shows a front-facing head."
        )
    arr = np.stack([first_valid if p is None else p for p in raw_pts], axis=0)
    smooth = arr.copy()
    smooth[:, :3, :] = gaussian_smooth_1d(arr[:, :3, :], sigma=1.5)
    smooth[:, 3:, :] = gaussian_smooth_1d(arr[:, 3:, :], sigma=3.5)

    os.makedirs(os.path.dirname(os.path.abspath(cache_path)), exist_ok=True)
    np.save(cache_path, smooth)
    del fa
    torch.cuda.empty_cache()
    return smooth


def build_lower_face_mask_512() -> np.ndarray:
    mask = np.zeros((512, 512), dtype=np.float32)
    cv2.ellipse(mask, center=(256, 382), axes=(108, 86), angle=0, startAngle=0, endAngle=360, color=1.0, thickness=-1)
    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=20.0, sigmaY=18.0)
    yy = np.arange(512, dtype=np.float32)[:, None]
    mask = np.clip(mask * np.clip((yy - 278.0) / 30.0, 0.0, 1.0), 0.0, 1.0)
    peak = mask.max()
    return mask / peak if peak > 1e-6 else mask


def match_color_mean(src_bgr: np.ndarray, ref_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    m = mask > 0.3
    if m.sum() < 100:
        return src_bgr
    src_lab = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    ref_lab = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    for c in range(3):
        src_lab[:, :, c] = np.clip(src_lab[:, :, c] + (ref_lab[:, :, c][m].mean() - src_lab[:, :, c][m].mean()), 0, 255)
    return cv2.cvtColor(src_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)


@torch.no_grad()
def run_gfpgan_batch(model, aligned_bgr_list: list[np.ndarray], device: torch.device) -> list[np.ndarray]:
    batch = []
    for bgr in aligned_bgr_list:
        rgb = (cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0 - 0.5) / 0.5
        batch.append(np.transpose(rgb, (2, 0, 1)))
    x = torch.from_numpy(np.ascontiguousarray(np.stack(batch, axis=0))).to(device=device, dtype=torch.float32)
    out, _ = model(x, return_rgb=False, randomize_noise=False)
    out = ((out.float().clamp(-1.0, 1.0) + 1.0) * 0.5 * 255.0).round().byte().permute(0, 2, 3, 1).cpu().numpy()
    return [cv2.cvtColor(u8, cv2.COLOR_RGB2BGR) for u8 in out]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="in_video", required=True)
    parser.add_argument("--base-video", required=True)
    parser.add_argument("--lm5pt-cache", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--runtime-root", default=os.path.expanduser("~/.local/share/digital_twin"))
    parser.add_argument("--alpha", type=float, default=0.90)
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args()

    os.environ["TORCH_HOME"] = os.path.join(args.runtime_root, "torch_cache")
    weights = os.path.join(args.runtime_root, "MuseTalk", "models", "gfpgan", "GFPGANv1.4.pth")
    if not os.path.exists(weights):
        raise FileNotFoundError(f"GFPGANv1.4 weights not found at {weights}. Run scripts/setup.sh.")

    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    pts5_base = get_template_5pt_landmarks(args.base_video, args.lm5pt_cache, "cuda" if torch.cuda.is_available() else "cpu")
    n_base = len(pts5_base)

    desc = spandrel.ModelLoader(device=device).load_from_file(weights)
    model = desc.model.to(device=device, dtype=torch.float32).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    mask_512 = build_lower_face_mask_512()

    cap = cv2.VideoCapture(args.in_video)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(round(cap.get(cv2.CAP_PROP_FPS) or 25.0))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    ffmpeg_cmd = [
        "ffmpeg", "-y", "-v", "warning",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{W}x{H}", "-pix_fmt", "bgr24", "-r", str(fps),
        "-i", "-",
        "-an", "-c:v", "libx264", "-preset", "medium", "-crf", "17",
        "-pix_fmt", "yuv420p",
        args.out,
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)

    buf_f, buf_a, buf_m = [], [], []

    def flush():
        if not buf_f:
            return
        restored_list = run_gfpgan_batch(model, buf_a, device)
        for ori, res, aln, M in zip(buf_f, restored_list, buf_a, buf_m):
            matched = match_color_mean(res, aln, mask_512)
            inv_M = cv2.invertAffineTransform(M)
            warped_face = cv2.warpAffine(matched, inv_M, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            warped_mask = cv2.warpAffine(mask_512 * args.alpha, inv_M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)[:, :, None]
            out = np.clip(ori.astype(np.float32) * (1.0 - warped_mask) + warped_face.astype(np.float32) * warped_mask + 0.5, 0, 255).astype(np.uint8)
            proc.stdin.write(out.tobytes())
        buf_f.clear()
        buf_a.clear()
        buf_m.clear()

    for idx in tqdm(range(total), desc=f"GFPGAN Sharpen (a={args.alpha})"):
        ret, frame = cap.read()
        if not ret:
            break
        pts5 = pts5_base[boomerang_index(idx, n_base)]
        M, _ = cv2.estimateAffinePartial2D(pts5, FFHQ_5PT_512, method=cv2.LMEDS)
        aligned = cv2.warpAffine(frame, M, (512, 512), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        buf_f.append(frame)
        buf_a.append(aligned)
        buf_m.append(M)
        if len(buf_f) >= args.batch_size:
            flush()

    flush()
    cap.release()
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"ffmpeg exited with code {rc}")
    print(f"GFPGAN DONE in {time.time() - t0:.1f}s -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
