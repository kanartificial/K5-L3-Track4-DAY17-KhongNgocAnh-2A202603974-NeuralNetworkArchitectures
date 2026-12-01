"""MNIST loaders. Images are 1x28x28 in [0,1], normalised to mean 0 / std 1."""
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset

MEAN, STD = 0.1307, 0.3081


def _load(root, train):
    from torchvision import datasets
    ds = datasets.MNIST(root, train=train, download=True)
    x = ds.data.float().div(255.0).unsqueeze(1)          # N,1,28,28
    return (x - MEAN) / STD, ds.targets.clone()


def mnist(root="data", n_train=None, seed=0, batch=128):
    """Return train/val/test loaders. The seed draws the training subset AND the val split,
    so different seeds see different data (that is what makes seed variance real)."""
    xtr, ytr = _load(root, True)
    xte, yte = _load(root, False)
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(xtr), generator=g)
    val_idx, pool = perm[:5000], perm[5000:]
    tr_idx = pool if n_train is None else pool[:n_train]
    tr = TensorDataset(xtr[tr_idx], ytr[tr_idx])
    va = TensorDataset(xtr[val_idx], ytr[val_idx])
    te = TensorDataset(xte, yte)
    return (DataLoader(tr, batch, shuffle=True, generator=g),
            DataLoader(va, 512), DataLoader(te, 512))


def fixed_permutation(seed=1234):
    """One pixel permutation, the same for every image (the 'shuffle test')."""
    return torch.randperm(28 * 28, generator=torch.Generator().manual_seed(seed))


def permute_pixels(x, perm):
    n = x.shape[0]
    return x.reshape(n, -1)[:, perm].reshape(n, 1, 28, 28)


def shift(x, dx):
    """Shift images right by dx pixels, filling with background."""
    bg = (0 - MEAN) / STD
    out = torch.full_like(x, bg)
    if dx >= 0:
        out[..., dx:] = x[..., :28 - dx] if dx else x
    else:
        out[..., :dx] = x[..., -dx:]
    return out


def random_shift(x, max_px=2):
    """Bước 3 · augmentation: dịch MỖI ảnh một khoảng ngẫu nhiên (dx, dy) trong [-max_px, max_px],
    phần lộ ra tô bằng màu nền. Chỉ dùng lúc train; val và test giữ nguyên.

    Gợi ý: F.pad ảnh thêm max_px mỗi phía (value = màu nền), rồi cắt lại một ô 28x28 ở vị trí ngẫu nhiên
    cho từng ảnh. Kết quả cùng shape với x."""
    if max_px <= 0:
        return x
    B, C, H, W = x.shape
    bg = (0 - MEAN) / STD
    padded = F.pad(x, (max_px, max_px, max_px, max_px), value=bg)
    top = torch.randint(0, 2 * max_px + 1, (B,), device=x.device)
    left = torch.randint(0, 2 * max_px + 1, (B,), device=x.device)
    b_idx = torch.arange(B, device=x.device)[:, None, None, None]
    c_idx = torch.arange(C, device=x.device)[None, :, None, None]
    r_idx = (top[:, None] + torch.arange(H, device=x.device))[:, None, :, None]
    k_idx = (left[:, None] + torch.arange(W, device=x.device))[:, None, None, :]
    return padded[b_idx, c_idx, r_idx, k_idx]
