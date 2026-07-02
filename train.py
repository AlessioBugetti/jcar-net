from utils_repro import set_seed, seed_worker, make_generator
import argparse
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.amp import autocast

import lpips
from model import NAFNetTiny
from dataset import JPEGPairDataset
from losses import CombinedLoss


def cycle(loader):
    while True:
        for batch in loader:
            yield batch


def compute_psnr(pred, target, max_val=1.0):
    mse = ((pred - target) ** 2).mean(dim=[1, 2, 3])
    return (10 * torch.log10(max_val**2 / (mse + 1e-12))).mean().item()


@torch.no_grad()
def validate(model, loaders_by_qf, device, lpips_fn):
    model.eval()
    per_qf = {}
    for qf, loader in loaders_by_qf.items():
        psnr_sum, lpips_sum, n = 0.0, 0.0, 0
        for batch in loader:
            lq = batch["lq"].to(device, non_blocking=True)
            gt = batch["gt"].to(device, non_blocking=True)
            pred = model(lq).clamp(0, 1)
            bs = lq.size(0)
            psnr_sum += compute_psnr(pred, gt) * bs
            lpips_sum += lpips_fn(pred * 2 - 1, gt * 2 - 1).mean().item() * bs
            n += bs
        per_qf[qf] = (psnr_sum / n, lpips_sum / n)
    model.train()
    psnr_mean = sum(v[0] for v in per_qf.values()) / len(per_qf)
    lpips_mean = sum(v[1] for v in per_qf.values()) / len(per_qf)
    return psnr_mean, lpips_mean, per_qf


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train_dir", required=True)
    p.add_argument("--val_dir", required=True)
    p.add_argument("--save_dir", default="./checkpoints")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--patch_size", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--total_iters", type=int, default=200_000)
    p.add_argument("--val_every", type=int, default=5000)
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--save_every", type=int, default=10000)
    p.add_argument("--num_workers", type=int, default=6)
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--qf_min", type=int, default=10)
    p.add_argument("--qf_max", type=int, default=90)
    p.add_argument(
        "--p_gray",
        type=float,
        default=0.25,
        help="Probability of sampling a grayscale (single-component) JPEG for a training sample.",
    )
    p.add_argument(
        "--val_qfs",
        default="10,30,50,70,90",
        help="QFs to validate on; the best checkpoint is selected by mean PSNR.",
    )
    p.add_argument(
        "--chroma_weight",
        type=float,
        default=3.0,
        help="Weight of the ChromaLoss (Cb/Cr). 0 to disable.",
    )
    p.add_argument(
        "--lpips_weight",
        type=float,
        default=0.1,
        help="Weight of the LPIPS loss (VGG). 0 to disable (also skips its forward pass).",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--deterministic",
        action="store_true",
        help="Disable cudnn.benchmark for bit-exact reproducibility.",
    )
    args = p.parse_args()

    set_seed(args.seed, deterministic=args.deterministic)

    device = "cuda"
    Path(args.save_dir).mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = True

    # Dataset
    train_ds = JPEGPairDataset(
        args.train_dir,
        args.patch_size,
        qf_range=(args.qf_min, args.qf_max),
        split="train",
        p_gray=args.p_gray,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=True,
        worker_init_fn=seed_worker,
        generator=make_generator(args.seed),
    )

    val_qfs = [int(q) for q in args.val_qfs.split(",") if q.strip()]
    val_loaders = {}
    for qf in val_qfs:
        ds = JPEGPairDataset(
            args.val_dir, args.patch_size, qf_range=(qf, qf), split="val"
        )
        val_loaders[qf] = DataLoader(
            ds,
            batch_size=4,
            shuffle=False,
            num_workers=2,
            pin_memory=True,
            worker_init_fn=seed_worker,
        )

    # Model
    model = NAFNetTiny(width=args.width).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"NAFNetTiny: {n_params / 1e6:.2f}M params")

    criterion = CombinedLoss(
        chroma_weight=args.chroma_weight,
        lpips_weight=args.lpips_weight,
        use_lpips=args.lpips_weight > 0,
    ).to(device)

    optimizer = Adam(model.parameters(), lr=args.lr, betas=(0.9, 0.9))
    scheduler = CosineAnnealingLR(optimizer, T_max=args.total_iters, eta_min=1e-7)

    lpips_fn = lpips.LPIPS(net="alex", verbose=False).to(device)
    for p_ in lpips_fn.parameters():
        p_.requires_grad = False

    start_it, best_psnr = 0, 0.0
    if args.resume:
        ck = torch.load(args.resume, map_location=device)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        start_it = ck["iter"]
        best_psnr = ck.get("best_psnr", 0.0)
        print(f"Resumed @ iter {start_it}, best PSNR {best_psnr:.3f}")

    train_iter = cycle(train_loader)
    model.train()
    t0 = time.time()
    running = {"loss": 0.0, "char": 0.0, "chroma": 0.0, "lpips": 0.0}

    for it in range(start_it, args.total_iters):
        batch = next(train_iter)
        lq = batch["lq"].to(device, non_blocking=True)
        gt = batch["gt"].to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with autocast("cuda", dtype=torch.bfloat16):
            pred = model(lq)
            loss, parts = criterion(pred, gt)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        running["loss"] += loss.item()
        running["char"] += parts["char"]
        running["chroma"] += parts["chroma"]
        running["lpips"] += parts.get("lpips", 0.0)

        if (it + 1) % args.log_every == 0:
            n = args.log_every
            elapsed = time.time() - t0
            lr = optimizer.param_groups[0]["lr"]
            print(
                f"[{it + 1:>7}/{args.total_iters}] "
                f"loss={running['loss'] / n:.4f} "
                f"char={running['char'] / n:.4f} "
                f"chroma={running['chroma'] / n:.4f} "
                f"lpips={running['lpips'] / n:.4f} "
                f"lr={lr:.2e}  ({elapsed:.1f}s/{n}it)"
            )
            running = {"loss": 0.0, "char": 0.0, "chroma": 0.0, "lpips": 0.0}
            t0 = time.time()

        if (it + 1) % args.val_every == 0:
            psnr, lp, per_qf = validate(model, val_loaders, device, lpips_fn)
            per_qf_str = "  ".join(
                f"qf{qf}:{ps:.2f}/{lp_qf:.3f}" for qf, (ps, lp_qf) in per_qf.items()
            )
            print(
                f"  [VAL it={it + 1}] meanPSNR={psnr:.3f}  meanLPIPS={lp:.4f}  "
                f"|  {per_qf_str}"
            )
            if psnr > best_psnr:
                best_psnr = psnr
                torch.save(
                    {"model": model.state_dict(), "iter": it + 1, "psnr": psnr},
                    Path(args.save_dir) / "best.pt",
                )
                print(f"  [VAL] new best PSNR -> saved best.pt")

        if (it + 1) % args.save_every == 0:
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "iter": it + 1,
                    "best_psnr": best_psnr,
                },
                Path(args.save_dir) / "latest.pt",
            )


if __name__ == "__main__":
    main()
