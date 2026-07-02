import io
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image


class JPEGPairDataset(Dataset):
    EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

    def __init__(
        self,
        image_dir,
        patch_size=256,
        qf_range=(10, 90),
        split="train",
        p_gray=0.0,
        p_double=0.5,
    ):
        super().__init__()
        self.image_dir = Path(image_dir)
        self.patch_size = patch_size
        self.qf_range = qf_range
        self.split = split
        self.p_gray = p_gray
        self.p_double = p_double

        self.paths = sorted(
            [p for p in self.image_dir.rglob("*") if p.suffix.lower() in self.EXTS]
        )
        if not self.paths:
            raise ValueError(f"No images in {image_dir}")
        print(f"[{split}] {len(self.paths)} images in {image_dir}")

    def __len__(self):
        return len(self.paths)

    def _load(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        return np.array(img)

    def _ensure_min_size(self, img):
        h, w = img.shape[:2]
        ph = self.patch_size
        if h < ph or w < ph:
            scale = ph / min(h, w) + 1e-3
            new_h, new_w = int(round(h * scale)), int(round(w * scale))
            img = np.array(Image.fromarray(img).resize((new_w, new_h), Image.BICUBIC))
        return img

    def _crop(self, img):
        h, w = img.shape[:2]
        ph = self.patch_size
        if self.split == "train":
            y = random.randint(0, h - ph)
            x = random.randint(0, w - ph)
        else:
            y = (h - ph) // 2
            x = (w - ph) // 2
        return img[y : y + ph, x : x + ph]

    def _augment(self, img):
        if random.random() < 0.5:
            img = img[:, ::-1].copy()
        if random.random() < 0.5:
            img = img[::-1, :].copy()
        k = random.randint(0, 3)
        if k:
            img = np.rot90(img, k).copy()
        return img

    def _jpeg(self, img_arr, qf):
        buf = io.BytesIO()
        Image.fromarray(img_arr).save(buf, format="JPEG", quality=int(qf))
        buf.seek(0)
        return np.array(Image.open(buf).convert("RGB"))

    def _jpeg_realistic(self, img_arr):
        qf1 = random.randint(*self.qf_range)
        ss1 = random.choice([0, 1, 2])
        buf = io.BytesIO()
        Image.fromarray(img_arr).save(buf, format="JPEG", quality=qf1, subsampling=ss1)
        buf.seek(0)
        out = np.array(Image.open(buf).convert("RGB"))
        if random.random() < self.p_double:
            qf2 = random.randint(*self.qf_range)
            ss2 = random.choice([0, 1, 2])
            buf = io.BytesIO()
            Image.fromarray(out).save(buf, format="JPEG", quality=qf2, subsampling=ss2)
            buf.seek(0)
            out = np.array(Image.open(buf).convert("RGB"))
        return out

    def _jpeg_gray(self, img_arr, qf):
        y = np.array(Image.fromarray(img_arr).convert("L"))
        buf = io.BytesIO()
        Image.fromarray(y).save(buf, format="JPEG", quality=int(qf))
        buf.seek(0)
        y_dec = np.array(Image.open(buf).convert("L"))
        clean = np.stack([y, y, y], axis=-1)
        comp = np.stack([y_dec, y_dec, y_dec], axis=-1)
        return comp, clean

    def __getitem__(self, idx):
        img = self._ensure_min_size(self._load(idx))
        img = self._crop(img)
        if self.split == "train":
            img = self._augment(img)
            qf = random.randint(*self.qf_range)
        else:
            qf = self.qf_range[0]

        if self.split == "train" and self.p_gray > 0 and random.random() < self.p_gray:
            comp, img = self._jpeg_gray(img, qf)
        elif self.split == "train":
            comp = self._jpeg_realistic(img)
        else:
            comp = self._jpeg(img, qf)

        gt = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
        lq = torch.from_numpy(comp).permute(2, 0, 1).float() / 255.0
        return {"lq": lq, "gt": gt, "qf": qf}
