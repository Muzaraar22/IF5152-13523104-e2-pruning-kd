"""ResNet-56 untuk CIFAR-10 (He dkk., 2016, Sec. 4.2) dengan shortcut opsi A.

Opsi A = shortcut identitas; saat stage berganti, input di-subsample 2x lalu
di-zero-pad pada dimensi kanal. Shortcut ini tanpa parameter, sehingga baseline
punya 0.85M parameter, sama dengan Li dkk. Tabel 1 (8.5e5).

`mids` = lebar conv pertama di setiap blok. Li dkk. hanya memangkas conv itu
pada ResNet CIFAR (conv kedua harus selebar shortcut identitas yang dijumlahkan),
jadi jaringan hasil pruning cukup dideskripsikan oleh `mids`.

Penomoran layer (untuk membaca "skip layer 16, 20, 38, 54" di paper): conv stem
= layer 1, blok b (1-based, 27 blok) punya conv1 = layer 2b dan conv2 = layer
2b+1. Dengan konvensi ini semua layer yang di-skip paper adalah conv1 sebuah
blok, dan pengurangan FLOP/parameter cocok persis dengan Tabel 1
(lihat src/check_flops.py).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

STAGE_WIDTHS = (16, 32, 64)


class ShortcutA(nn.Module):
    """Shortcut opsi A: subsample spasial + zero-pad kanal (tanpa parameter)."""

    def __init__(self, in_planes, out_planes, stride):
        super().__init__()
        self.stride = stride
        pad = out_planes - in_planes
        self.front, self.back = pad // 2, pad - pad // 2

    def forward(self, x):
        if self.stride > 1:
            x = x[:, :, ::self.stride, ::self.stride]
        return F.pad(x, (0, 0, 0, 0, self.front, self.back))


class BasicBlock(nn.Module):
    """conv3x3 -> BN -> ReLU -> conv3x3 -> BN, + shortcut, -> ReLU."""

    def __init__(self, in_planes, mid_planes, out_planes, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, mid_planes, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_planes)
        self.conv2 = nn.Conv2d(mid_planes, out_planes, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_planes)
        if stride != 1 or in_planes != out_planes:
            self.shortcut = ShortcutA(in_planes, out_planes, stride)
        else:
            self.shortcut = nn.Identity()

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class ResNetCifar(nn.Module):
    """ResNet-(6n+2) untuk CIFAR; `mids` mengatur lebar conv1 tiap blok."""

    def __init__(self, depth=56, mids=None, num_classes=10):
        super().__init__()
        assert (depth - 2) % 6 == 0, "depth harus 6n+2"
        self.depth = depth
        self.n = (depth - 2) // 6
        default = [w for w in STAGE_WIDTHS for _ in range(self.n)]
        self.mids = list(mids) if mids is not None else default
        assert len(self.mids) == 3 * self.n

        self.conv1 = nn.Conv2d(3, 16, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        blocks, in_planes, b = [], 16, 0
        for s, w in enumerate(STAGE_WIDTHS):
            for i in range(self.n):
                stride = 2 if (s > 0 and i == 0) else 1
                blocks.append(BasicBlock(in_planes, self.mids[b], w, stride))
                in_planes, b = w, b + 1
        self.blocks = nn.Sequential(*blocks)
        self.fc = nn.Linear(64, num_classes)
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.blocks(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.fc(x)

    def block_stage(self, b):
        """Stage (0, 1, 2) dari blok b (0-based)."""
        return b // self.n

    @staticmethod
    def conv1_layer_id(b):
        """Nomor layer gaya paper untuk conv1 blok b (b 0-based)."""
        return 2 * (b + 1)

    def arch(self):
        return {"depth": self.depth, "mids": list(self.mids)}


def build_model(arch=None):
    arch = arch or {"depth": 56, "mids": None}
    return ResNetCifar(depth=arch.get("depth", 56), mids=arch.get("mids"))


def save_checkpoint(model, path, extra=None):
    """Simpan arsitektur (mids) + bobot, agar model pruning bisa dibangun ulang."""
    torch.save({"arch": model.arch(), "state_dict": model.state_dict(), **(extra or {})}, path)


def load_checkpoint(path, device="cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(ckpt["arch"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device), ckpt
