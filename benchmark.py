import argparse
import json
import math
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode

from model import NAFNetTiny


EXTS = {".bmp", ".png", ".jpg", ".jpeg"}


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def calc_psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 20 * math.log10(255.0 / math.sqrt(mse))


def _ssim_channel(img1, img2):
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    img1, img2 = img1.astype(np.float64), img2.astype(np.float64)
    k = cv2.getGaussianKernel(11, 1.5)
    w = np.outer(k, k.transpose())
    mu1 = cv2.filter2D(img1, -1, w)[5:-5, 5:-5]
    mu2 = cv2.filter2D(img2, -1, w)[5:-5, 5:-5]
    s1 = cv2.filter2D(img1**2, -1, w)[5:-5, 5:-5] - mu1**2
    s2 = cv2.filter2D(img2**2, -1, w)[5:-5, 5:-5] - mu2**2
    s12 = cv2.filter2D(img1 * img2, -1, w)[5:-5, 5:-5] - mu1 * mu2
    m = ((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / (
        (mu1**2 + mu2**2 + c1) * (s1 + s2 + c2)
    )
    return m.mean()


def calc_ssim(a, b):
    return float(np.mean([_ssim_channel(a[..., i], b[..., i]) for i in range(3)]))


def _rgb2y(img):
    y = np.dot(img.astype(np.float32), [65.481, 128.553, 24.966]) / 255.0 + 16.0
    return y.round().astype(np.uint8)


def _bef(img, block=8):
    h, w = img.shape[:2]
    hb = set(range(block - 1, w - 1, block))
    vb = set(range(block - 1, h - 1, block))
    hbc, vbc = set(range(w - 1)) - hb, set(range(h - 1)) - vb
    dh = (img[:, :-1] - img[:, 1:]) ** 2
    dv = (img[:-1, :] - img[1:, :]) ** 2
    d_b = dh[:, sorted(hb)].sum() + dv[sorted(vb), :].sum()
    d_bc = dh[:, sorted(hbc)].sum() + dv[sorted(vbc), :].sum()
    n_hb = h * (w / block - 1)
    n_vb = w * (h / block - 1)
    d_b /= n_hb + n_vb
    d_bc /= (h * (w - 1) - n_hb) + (w * (h - 1) - n_vb)
    eta = math.log2(block) / math.log2(min(h, w)) if d_b > d_bc else 0
    return eta * (d_b - d_bc)


def calc_psnrb(gt, out):
    mse = np.mean((gt.astype(np.float64) - out.astype(np.float64)) ** 2)
    mse += _bef(_rgb2y(out).astype(np.float64))
    return 20 * math.log10(255.0 / math.sqrt(mse))


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def load_model(path, width, device):
    model = NAFNetTiny(width=width)
    ck = torch.load(path, map_location="cpu")
    model.load_state_dict(ck["model"] if "model" in ck else ck)
    return model.to(device).eval()


def jpeg_cv2(rgb, qf):
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    _, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(qf)])
    return cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def to_tensor(arr, device):
    t = torch.from_numpy(arr).permute(2, 0, 1).float().div(255)
    return t.unsqueeze(0).to(device)


def to_uint8(t):
    arr = t.squeeze(0).float().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    return (arr * 255.0).round().astype(np.uint8)


def parse_sizes(s):
    return [tuple(int(v) for v in item.lower().split("x")) for item in s.split(",")]


def time_cuda(fn, warmup, reps):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(reps):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return float(np.mean(times)), float(np.median(times))


# --------------------------------------------------------------------------
# Quality
# --------------------------------------------------------------------------
@torch.no_grad()
def bench_quality(model, test_dir, qfs, device):
    import pyiqa

    lpips = pyiqa.create_metric("lpips", device=device)
    dists = pyiqa.create_metric("dists", device=device)

    paths = sorted(f for f in Path(test_dir).iterdir() if f.suffix.lower() in EXTS)
    if not paths:
        raise SystemExit(f"No images in {test_dir}")
    gts = [cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB) for p in paths]
    print(f"\n{len(gts)} images in {test_dir}")

    keys = ("psnr", "ssim", "psnrb", "lpips", "dists")
    results = {}
    for qf in qfs:
        acc = {src: {k: [] for k in keys} for src in ("jpeg", "jcarnet")}
        for gt in gts:
            lq = jpeg_cv2(gt, qf)
            out = to_uint8(model(to_tensor(lq, device)))
            gt_t = to_tensor(gt, device)
            for src, img in (("jpeg", lq), ("jcarnet", out)):
                img_t = to_tensor(img, device)
                acc[src]["psnr"].append(calc_psnr(img, gt))
                acc[src]["ssim"].append(calc_ssim(img, gt))
                acc[src]["psnrb"].append(calc_psnrb(gt, img))
                acc[src]["lpips"].append(lpips(img_t, gt_t).item())
                acc[src]["dists"].append(dists(img_t, gt_t).item())
        results[qf] = {
            src: {k: float(np.mean(v)) for k, v in d.items()} for src, d in acc.items()
        }

    print("\n===== Quality (RGB, OpenCV JPEG, border 0) =====")
    print(f"  {'QF':>3} | {'':<8} | {'PSNR↑':>6} | {'SSIM↑':>6} | {'PSNR-B↑':>7} | "
          f"{'LPIPS↓':>6} | {'DISTS↓':>6}")
    for qf, r in results.items():
        for src, name in (("jpeg", "JPEG"), ("jcarnet", "JCAR-Net")):
            m = r[src]
            print(f"  {qf:>3} | {name:<8} | {m['psnr']:6.2f} | {m['ssim']:6.4f} | "
                  f"{m['psnrb']:7.2f} | {m['lpips']:6.4f} | {m['dists']:6.4f}")
    return results


# --------------------------------------------------------------------------
# TensorRT
# --------------------------------------------------------------------------
class TRTRunner:
    """Fixed-shape TensorRT engine fed with torch CUDA tensors."""

    def __init__(self, engine_bytes, trt):
        self.runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        self.engine = self.runtime.deserialize_cuda_engine(engine_bytes)
        self.context = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.inp = next(n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT)
        self.out = next(n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT)
        dtype = torch.float16 if self.engine.get_tensor_dtype(self.inp) == trt.DataType.HALF else torch.float32
        self.dtype = dtype
        self.x = torch.empty(tuple(self.engine.get_tensor_shape(self.inp)), dtype=dtype, device="cuda")
        self.y = torch.empty(tuple(self.engine.get_tensor_shape(self.out)), dtype=dtype, device="cuda")
        self.context.set_tensor_address(self.inp, self.x.data_ptr())
        self.context.set_tensor_address(self.out, self.y.data_ptr())

    def run(self):
        self.context.execute_async_v3(torch.cuda.current_stream().cuda_stream)

    def __call__(self, x):
        self.x.copy_(x.to(self.dtype))
        self.run()
        return self.y.float()


def build_trt(model, size, fp16, cache_dir, use_onnxsim, tag, workspace_mib):
    """Return a serialized engine. With cache_dir=None nothing is kept on disk."""
    import tensorrt as trt

    h, w = size
    prec = "fp16" if fp16 else "fp32"
    gpu = torch.cuda.get_device_name().replace(" ", "_")
    sim = "sim" if use_onnxsim else "nosim"
    stem = f"{tag}_{h}x{w}_{prec}_{sim}"

    if cache_dir is None:
        with tempfile.TemporaryDirectory() as tmp:
            return _build_trt(model, size, fp16, Path(tmp) / f"{stem}.onnx",
                              use_onnxsim, workspace_mib)

    engine_path = cache_dir / f"{stem}_trt{trt.__version__}_{gpu}.engine"
    if engine_path.exists():
        print(f"  [trt] cached engine {engine_path.name}")
        return engine_path.read_bytes()
    cache_dir.mkdir(parents=True, exist_ok=True)
    engine_bytes = _build_trt(model, size, fp16, cache_dir / f"{stem}.onnx",
                              use_onnxsim, workspace_mib)
    engine_path.write_bytes(engine_bytes)
    return engine_bytes


def _build_trt(model, size, fp16, onnx_path, use_onnxsim, workspace_mib):
    import onnx
    import tensorrt as trt

    h, w = size
    prec = "fp16" if fp16 else "fp32"
    dtype = torch.float16 if fp16 else torch.float32
    m = NAFNetTiny(width=model.intro.out_channels)
    m.load_state_dict(model.state_dict())
    m = m.to("cuda", dtype).eval()
    x = torch.rand(1, 3, h, w, device="cuda", dtype=dtype)
    torch.onnx.export(
        m, (x,), str(onnx_path), input_names=["input"], output_names=["output"],
        opset_version=17, dynamo=False,
    )
    if use_onnxsim:
        import onnxsim

        proto = onnx.load(str(onnx_path))
        n_before = len(proto.graph.node)
        proto, ok = onnxsim.simplify(proto)
        if not ok:
            raise RuntimeError("onnxsim check failed")
        onnx.save(proto, str(onnx_path))
        print(f"  [onnxsim] {n_before} -> {len(proto.graph.node)} nodes")

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    # TensorRT >= 10.12 builds reduced precision through strongly typed networks:
    # the FP16 engine comes from an FP16 ONNX graph.
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx_path.read_bytes()):
        errs = "\n".join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f"ONNX parse failed:\n{errs}")
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_mib << 20)
    print(f"  [trt] building {prec} engine {h}x{w} (may take a few minutes)...")
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("TensorRT engine build failed")
    return bytes(serialized)


def sample_image(test_dir, size, qf=10):
    """A real JPEG-compressed LIVE1 image resized to `size`, for accuracy checks."""
    paths = sorted(f for f in Path(test_dir).iterdir() if f.suffix.lower() in EXTS)
    if not paths:
        return None
    img = cv2.cvtColor(cv2.imread(str(paths[0])), cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (size[1], size[0]), interpolation=cv2.INTER_CUBIC)
    return jpeg_cv2(img, qf)


# --------------------------------------------------------------------------
# Speed
# --------------------------------------------------------------------------
@torch.no_grad()
def bench_speed(model, args):
    n_params = sum(p.numel() for p in model.parameters())
    with FlopCounterMode(display=False) as fc:
        model(torch.rand(1, 3, 256, 256, device="cuda"))
    gmacs = fc.get_total_flops() / 2 / 1e9

    print("\n===== Speed =====")
    print(f"  GPU    : {torch.cuda.get_device_name()}")
    print(f"  Params : {n_params / 1e6:.2f} M")
    print(f"  GMACs  : {gmacs:.2f} (256x256 input)")

    trt_ok = False
    if args.trt:
        try:
            import tensorrt  # noqa: F401
            import onnx  # noqa: F401

            trt_ok = True
        except ImportError:
            print("  [trt] tensorrt/onnx not installed: run `uv sync --extra trt`. Skipping.")

    rows = []
    for h, w in parse_sizes(args.sizes):
        x = torch.rand(1, 3, h, w, device="cuda")
        ref = None
        sample = sample_image(args.test_dir, (h, w))
        if sample is not None:
            ref = model(to_tensor(sample, "cuda"))

        variants = [
            ("PyTorch FP32", lambda: model(x)),
            ("PyTorch FP16", lambda: _autocast(model, x)),
        ]
        for name, fn in variants:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            mean, med = time_cuda(fn, args.warmup, args.reps)
            mem = torch.cuda.max_memory_allocated() / 2**20
            acc = None
            if ref is not None and name.endswith("FP16"):
                acc = calc_psnr(to_uint8(_autocast(model, to_tensor(sample, "cuda"))), to_uint8(ref))
            rows.append(_row(h, w, name, mean, med, mem, acc))

        if trt_ok:
            import tensorrt as trt

            for fp16 in (False, True):
                name = f"TensorRT {'FP16' if fp16 else 'FP32'}"
                cache = Path(args.trt_cache) if args.trt_cache else None
                try:
                    eng = build_trt(model, (h, w), fp16, cache,
                                    not args.no_onnxsim, Path(args.checkpoint).stem,
                                    args.trt_workspace)
                    # TensorRT allocates outside the torch caching allocator:
                    # measure its footprint (weights + activations + I/O) as the
                    # drop in free device memory.
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                    free_before = torch.cuda.mem_get_info()[0]
                    runner = TRTRunner(eng, trt)
                    del eng
                except Exception as e:  # noqa: BLE001
                    print(f"  [trt] {name} {h}x{w} failed: {e}")
                    continue
                mean, med = time_cuda(runner.run, args.warmup, args.reps)
                mem = (free_before - torch.cuda.mem_get_info()[0]) / 2**20
                acc = None
                if ref is not None:
                    acc = calc_psnr(to_uint8(runner(to_tensor(sample, "cuda"))), to_uint8(ref))
                rows.append(_row(h, w, name, mean, med, mem, acc))
                del runner
                torch.cuda.empty_cache()

    print(f"\n  {'size':>10} | {'backend':<13} | {'mean ms':>8} | {'median ms':>9} | "
          f"{'img/s':>7} | {'GPU MiB':>8} | {'PSNR vs FP32':>12}")
    for r in rows:
        acc = f"{r['psnr_vs_fp32']:.2f} dB" if r["psnr_vs_fp32"] is not None else "—"
        print(f"  {r['size']:>10} | {r['backend']:<13} | {r['mean_ms']:8.2f} | "
              f"{r['median_ms']:9.2f} | {r['img_per_s']:7.1f} | {r['peak_mem_mib']:8.0f} | {acc:>12}")
    print("  GPU MiB: peak torch allocation for PyTorch, device memory taken by the "
          "engine for TensorRT.")
    print("  PSNR vs FP32: agreement of the uint8 output with PyTorch FP32 on a "
          "resized LIVE1 image at QF 10 (higher = closer).")
    return {"params_M": n_params / 1e6, "gmacs_256": gmacs,
            "gpu": torch.cuda.get_device_name(), "latency": rows}


def _autocast(model, x):
    with torch.autocast("cuda", dtype=torch.float16):
        return model(x)


def _row(h, w, name, mean, med, mem, acc):
    return {"size": f"{h}x{w}", "backend": name, "mean_ms": mean, "median_ms": med,
            "img_per_s": 1000.0 / mean, "peak_mem_mib": mem, "psnr_vs_fp32": acc}


def main():
    p = argparse.ArgumentParser(description="Benchmark JCAR-Net quality and speed.")
    p.add_argument("--checkpoint", default="checkpoints/jcarnet_w32.pth")
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--test_dir", default="testsets/LIVE1_color")
    p.add_argument("--qfs", default="10,20,30,40")
    p.add_argument("--sizes", default="512x768,1080x1920",
                   help="comma-separated HxW input sizes for the speed benchmark")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--reps", type=int, default=50)
    p.add_argument("--trt", action="store_true", help="also benchmark TensorRT engines")
    p.add_argument("--trt_cache", default=None,
                   help="directory where ONNX models and TensorRT engines are kept and "
                        "reused (engines are a few hundred MB each). Default: build in "
                        "memory, nothing written to disk.")
    p.add_argument("--trt_workspace", type=int, default=1024,
                   help="TensorRT builder workspace limit in MiB")
    p.add_argument("--no_onnxsim", action="store_true",
                   help="build TensorRT engines from the raw ONNX export")
    p.add_argument("--skip_quality", action="store_true")
    p.add_argument("--skip_speed", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", default=None, help="optional JSON file for the results")
    args = p.parse_args()

    model = load_model(args.checkpoint, args.width, args.device)
    print(f"Loaded {args.checkpoint} on {args.device}")

    results = {}
    if not args.skip_quality:
        results["quality"] = bench_quality(
            model, args.test_dir, [int(q) for q in args.qfs.split(",")], args.device
        )
    if not args.skip_speed:
        if args.device != "cuda":
            print("Speed benchmark requires CUDA: skipping.")
        else:
            results["speed"] = bench_speed(model, args)

    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2))
        print(f"\nSaved {args.out}")


if __name__ == "__main__":
    main()
