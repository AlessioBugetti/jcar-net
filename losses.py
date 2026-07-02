import torch
import torch.nn as nn


class CharbonnierLoss(nn.Module):
    def __init__(self, eps=1e-3):
        super().__init__()
        self.eps = eps

    def forward(self, pred, target):
        diff = pred - target
        return torch.sqrt(diff * diff + self.eps**2).mean()


class ChromaLoss(nn.Module):
    def __init__(self, eps=1e-3):
        super().__init__()
        self.eps = eps
        self.register_buffer(
            "M",
            torch.tensor(
                [
                    [-0.168736, -0.331264, 0.500000],
                    [0.500000, -0.418688, -0.081312],
                ]
            ),
        )

    def _to_cbcr(self, x):
        return torch.einsum("ij,bjhw->bihw", self.M.to(x.dtype), x)

    def forward(self, pred, target):
        diff = self._to_cbcr(pred) - self._to_cbcr(target)
        return torch.sqrt(diff * diff + self.eps**2).mean()


class CombinedLoss(nn.Module):
    def __init__(self, chroma_weight=3.0, lpips_weight=0.1, use_lpips=True):
        super().__init__()
        self.char = CharbonnierLoss()
        self.chroma = ChromaLoss()
        self.chroma_weight = chroma_weight
        self.lpips_weight = lpips_weight
        self.use_lpips = use_lpips
        if use_lpips:
            import lpips

            self.lpips = lpips.LPIPS(net="vgg", verbose=False).eval()
            for p in self.lpips.parameters():
                p.requires_grad = False

    def forward(self, pred, target):
        l_char = self.char(pred, target)
        l_chroma = self.chroma(pred, target)
        total = l_char + self.chroma_weight * l_chroma
        out = {
            "char": l_char.detach().item(),
            "chroma": l_chroma.detach().item(),
        }
        if self.use_lpips:
            l_lp = self.lpips(pred * 2 - 1, target * 2 - 1).mean()
            out["lpips"] = l_lp.detach().item()
            total = total + self.lpips_weight * l_lp
        return total, out
