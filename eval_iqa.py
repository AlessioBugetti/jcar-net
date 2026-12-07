import argparse
import io
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import pyiqa

from model import NAFNetTiny


EXTS = {".bmp", ".png", ".jpg", ".jpeg"}

# (name, lower_is_better, full_reference)
METRICS = [
    ("lpips", True, True),
    ("dists", True, True),
    ("psnr_cb", False, True),
    ("psnr_cr", False, True),
    ("musiq", False, False),
    ("maniqa", False, False),
    ("clipiqa", False, False),
]


class PsnrCbCr:
    _M = torch.tensor(
        [
            [-0.168736, -0.331264, 0.500000],
            [0.500000, -0.418688, -0.081312],
        ]
    )

    def __init__(self, channel, device):
        assert channel in (0, 1)
        self.channel = channel
        self.M = self._M.to(device)

    def __call__(self, pred, gt):
        pred_c = torch.einsum("ij,bjhw->bihw", self.M, pred)[
            :, self.channel : self.channel + 1
        ]
        gt_c = torch.einsum("ij,bjhw->bihw", self.M, gt)[
            :, self.channel : self.channel + 1
        ]
        mse = ((pred_c - gt_c) ** 2).mean()
        return 10 * torch.log10(1.0 / (mse + 1e-12))


def to_tensor(img_arr, device):
    return (
        torch.from_numpy(img_arr)
        .permute(2, 0, 1)
        .float()
        .div(255)
        .unsqueeze(0)
        .to(device)
    )


def jpeg_compress(img_arr, qf):
    buf = io.BytesIO()
    Image.fromarray(img_arr).save(buf, format="JPEG", quality=int(qf))
    buf.seek(0)
    return np.array(Image.open(buf).convert("RGB"))


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--test_dir", default="testsets/LIVE1_color")
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--qfs", default="5,10,20")
    p.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="cuda or cpu (default: auto).",
    )
    args = p.parse_args()

    device = args.device

    model = NAFNetTiny(width=args.width).to(device).eval()
    ck = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ck["model"] if "model" in ck else ck)
    print(f"Loaded {args.checkpoint}")

    print("Loading IQA metrics (first run downloads weights)...")
    iqa = {}
    for name, _, _ in METRICS:
        if name == "psnr_cb":
            iqa[name] = PsnrCbCr(channel=0, device=device)
        elif name == "psnr_cr":
            iqa[name] = PsnrCbCr(channel=1, device=device)
        else:
            iqa[name] = pyiqa.create_metric(name, device=device, as_loss=False)

    paths = sorted(f for f in Path(args.test_dir).iterdir() if f.suffix.lower() in EXTS)
    if not paths:
        raise SystemExit(f"No images in {args.test_dir}")
    print(f"{len(paths)} images in {args.test_dir}\n")

    qfs = [int(q) for q in args.qfs.split(",")]
    all_results = {}

    for qf in qfs:
        sums = {name: {"lq": 0.0, "pred": 0.0} for name, _, _ in METRICS}
        n = 0
        for f in paths:
            gt_arr = np.array(Image.open(f).convert("RGB"))
            lq_arr = jpeg_compress(gt_arr, qf)
            gt = to_tensor(gt_arr, device)
            lq = to_tensor(lq_arr, device)
            pred = model(lq).clamp(0, 1)

            for name, _, fr in METRICS:
                m = iqa[name]
                v_lq = m(lq, gt).item() if fr else m(lq).item()
                v_pred = m(pred, gt).item() if fr else m(pred).item()
                sums[name]["lq"] += v_lq
                sums[name]["pred"] += v_pred
            n += 1
            print(f"  qf{qf} [{n}/{len(paths)}] {f.name}", end="\r")

        print(" " * 80, end="\r")
        print(f"=== QF {qf}  (n={n}) ===")
        print(f"  {'metric':<8} {'arrow':<3} {'lq':>10} -> {'pred':>10}    delta")
        results = {}
        for name, lower_is_better, _ in METRICS:
            mlq = sums[name]["lq"] / n
            mpr = sums[name]["pred"] / n
            arrow = "↓" if lower_is_better else "↑"
            delta = (mlq - mpr) if lower_is_better else (mpr - mlq)
            sign = "+" if delta >= 0 else ""
            print(
                f"  {name:<8} ({arrow})  {mlq:>10.4f} -> {mpr:>10.4f}   {sign}{delta:.4f}"
            )
            results[name] = {"lq": mlq, "pred": mpr, "delta": delta}
        all_results[qf] = results
        print()

    # Riepilogo compatto
    print("===== Recap =====")
    header = "  QF |" + "".join(f" {name:>9} |" for name, _, _ in METRICS)
    print(header)
    print("-" * len(header))
    for qf in qfs:
        row = f"  {qf:>2} |"
        for name, _, _ in METRICS:
            row += f" {all_results[qf][name]['pred']:>9.4f} |"
        print(row)


if __name__ == "__main__":
    main()
