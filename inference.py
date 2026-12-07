import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from model import NAFNetTiny


IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


@torch.no_grad()
def restore(model, in_path, out_path, device):
    img = np.array(Image.open(in_path).convert("RGB"))
    t = torch.from_numpy(img).permute(2, 0, 1).float().div(255).unsqueeze(0).to(device)
    pred = model(t).clamp(0, 1)
    arr = (pred.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(out_path)


def main():
    p = argparse.ArgumentParser(
        description="Restore JPEG-compressed images with a trained JCAR-Net checkpoint.",
    )
    p.add_argument("--checkpoint", required=True)
    p.add_argument(
        "--input",
        required=True,
        help="path to a single image or a directory (walked recursively).",
    )
    p.add_argument(
        "--output",
        required=True,
        help=(
            "output path. If --input is a single file and --output has an image "
            "extension, --output is treated as the destination file; otherwise "
            "--output is treated as a directory and the result is written under "
            "it using the input filename(s)."
        ),
    )
    p.add_argument("--width", type=int, default=32, help="NAFNet-Tiny base width.")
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
    print(f"Loaded {args.checkpoint} on {device}")

    inp = Path(args.input)
    out = Path(args.output)

    if not inp.exists():
        raise SystemExit(f"--input does not exist: {inp}")

    if inp.is_file():
        if out.suffix.lower() in IMG_EXTS:
            target = out
        else:
            out.mkdir(parents=True, exist_ok=True)
            target = out / inp.name
        restore(model, inp, target, device)
        print(f"saved: {target}")
        return

    files = [f for f in sorted(inp.rglob("*")) if f.suffix.lower() in IMG_EXTS]
    if not files:
        raise SystemExit(f"no images under {inp}")
    out.mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(files, 1):
        target = out / f.relative_to(inp)
        restore(model, f, target, device)
        print(f"  [{i}/{len(files)}] {f.name} -> {target}")


if __name__ == "__main__":
    main()
