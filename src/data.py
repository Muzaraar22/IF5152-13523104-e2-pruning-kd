"""CIFAR-10 disimpan seluruhnya di GPU, augmentasi juga dilakukan di GPU.

Colab hanya punya 2 core CPU, jadi DataLoader biasa (crop+flip PIL per citra)
menjadi bottleneck untuk model sekecil ResNet-56. Seluruh 50k citra uint8
(~150 MB) disimpan di GPU, lalu pad-4 random crop + horizontal flip dilakukan
sebagai operasi tensor per batch.

Augmentasi mengikuti He dkk. (2016): zero padding 4 piksel, random crop 32x32,
random horizontal flip. Normalisasi memakai mean/std per kanal (He dkk. memakai
pengurangan mean per piksel; perbedaan ini dicatat di laporan).
"""
import math

import torch
import torch.nn.functional as F
import torchvision

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)


class GPUCifar10:
    """Iterator batch CIFAR-10 yang seluruh datanya ada di device."""

    def __init__(self, root, train, device, batch_size=128, augment=False,
                 shuffle=False, subset=None, seed=0):
        ds = torchvision.datasets.CIFAR10(root=root, train=train, download=True)
        x = torch.from_numpy(ds.data).permute(0, 3, 1, 2).contiguous()  # N,3,32,32 uint8
        y = torch.tensor(ds.targets, dtype=torch.long)
        if subset is not None:
            x, y = x[:subset], y[:subset]
        self.device = device
        self.x = x.to(device)
        self.y = y.to(device)
        self.batch_size = batch_size
        self.augment = augment
        self.shuffle = shuffle
        # Acak memakai generator CPU ber-seed: urutan batch dan augmentasi sama
        # untuk seed yang sama (dan jalan di CUDA/MPS/CPU).
        self.gen = torch.Generator().manual_seed(seed)
        self.mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1) * 255.0
        self.std = torch.tensor(STD, device=device).view(1, 3, 1, 1) * 255.0
        self._ar32 = torch.arange(32, device=device)

    def __len__(self):
        return math.ceil(len(self.y) / self.batch_size)

    @property
    def num_samples(self):
        return len(self.y)

    def _augment(self, xb):
        """Pad 4 piksel, random crop 32x32, random flip horizontal."""
        b = xb.shape[0]
        xp = F.pad(xb, (4, 4, 4, 4))  # zero padding di ruang piksel, sama seperti RandomCrop(padding=4)
        ox = torch.randint(0, 9, (b,), generator=self.gen).to(self.device)
        oy = torch.randint(0, 9, (b,), generator=self.gen).to(self.device)
        rows = (oy[:, None] + self._ar32)[:, None, :, None]          # B,1,32,1
        cols = (ox[:, None] + self._ar32)[:, None, None, :]          # B,1,1,32
        bidx = torch.arange(b, device=self.device)[:, None, None, None]
        cidx = torch.arange(3, device=self.device)[None, :, None, None]
        xc = xp[bidx, cidx, rows, cols]                               # B,3,32,32
        flip = (torch.rand(b, generator=self.gen) < 0.5).to(self.device)
        return torch.where(flip[:, None, None, None], xc.flip(3), xc)

    def __iter__(self):
        n = len(self.y)
        if self.shuffle:
            idx = torch.randperm(n, generator=self.gen).to(self.device)
        else:
            idx = torch.arange(n, device=self.device)
        for s in range(0, n, self.batch_size):
            b = idx[s:s + self.batch_size]
            xb = self.x[b].float()
            if self.augment:
                xb = self._augment(xb)
            yield (xb - self.mean) / self.std, self.y[b]


def make_loaders(root, device, batch_size=128, seed=0, smoke=False):
    """Loader train (augmentasi, diacak) dan test. Smoke test memakai 2k/1k citra."""
    sub_train = 2048 if smoke else None
    sub_test = 1024 if smoke else None
    train = GPUCifar10(root, True, device, batch_size, augment=True, shuffle=True,
                       subset=sub_train, seed=seed)
    test = GPUCifar10(root, False, device, 500, augment=False, shuffle=False,
                      subset=sub_test, seed=seed)
    return train, test
