"""Loop training / evaluasi dan loss knowledge distillation."""
import time

import torch
import torch.nn.functional as F


def kd_loss(student_logits, teacher_logits, targets, T=4.0, alpha=0.9):
    """Loss KD Hinton dkk. (2015):
        alpha * T^2 * KL(softmax(t/T) || softmax(s/T)) + (1 - alpha) * CE(s, y)
    Faktor T^2 menjaga gradien soft target setara dengan gradien hard target
    (gradien soft target mengecil sebanding 1/T^2). Dihitung dalam fp32.
    """
    s = student_logits.float()
    t = teacher_logits.float()
    soft = F.kl_div(F.log_softmax(s / T, dim=1), F.softmax(t / T, dim=1),
                    reduction="batchmean") * (T * T)
    hard = F.cross_entropy(s, targets)
    return alpha * soft + (1.0 - alpha) * hard


def _autocast(device, enabled):
    """AMP fp16, hanya aktif di CUDA."""
    return torch.autocast(device_type=device.type, dtype=torch.float16,
                          enabled=enabled and device.type == "cuda")


@torch.no_grad()
def evaluate(model, loader, device, amp=True):
    """Akurasi (%) dan loss rata-rata pada loader."""
    model.eval()
    correct, total, loss_sum = 0, 0, 0.0
    for x, y in loader:
        with _autocast(device, amp):
            logits = model(x)
        loss_sum += F.cross_entropy(logits.float(), y, reduction="sum").item()
        correct += (logits.argmax(1) == y).sum().item()
        total += y.numel()
    return {"acc": 100.0 * correct / total, "loss": loss_sum / total}


def train_one_epoch(model, loader, optimizer, scaler, device, amp=True,
                    teacher=None, T=4.0, alpha=0.9):
    """Satu epoch training; pakai loss KD kalau teacher diberikan."""
    model.train()
    if teacher is not None:
        teacher.eval()
    correct = torch.zeros((), device=device)
    loss_sum = torch.zeros((), device=device)
    total = 0
    for x, y in loader:
        with _autocast(device, amp):
            logits = model(x)
            if teacher is not None:
                with torch.no_grad():
                    t_logits = teacher(x)
                loss = kd_loss(logits, t_logits, y, T, alpha)
            else:
                loss = F.cross_entropy(logits.float(), y)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        # akumulasi di device: tidak perlu sinkronisasi host setiap iterasi
        loss_sum += loss.detach().float() * y.numel()
        correct += (logits.argmax(1) == y).sum()
        total += y.numel()
    return {"acc": 100.0 * correct.item() / total, "loss": loss_sum.item() / total}


def make_scaler(device, amp):
    """GradScaler untuk AMP (nonaktif di luar CUDA)."""
    enabled = amp and device.type == "cuda"
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):  # PyTorch lama
        return torch.cuda.amp.GradScaler(enabled=enabled)


def fit(model, train_loader, test_loader, optimizer, scheduler, epochs, device,
        amp=True, teacher=None, T=4.0, alpha=0.9, on_epoch_end=None, start_epoch=0,
        scaler=None, history=None):
    """Training beberapa epoch + evaluasi test per epoch. Mengembalikan (history, peak VRAM MB)."""
    scaler = scaler or make_scaler(device, amp)
    history = history if history is not None else []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for epoch in range(start_epoch, epochs):
        t0 = time.time()
        lr = optimizer.param_groups[0]["lr"]
        tr = train_one_epoch(model, train_loader, optimizer, scaler, device, amp, teacher, T, alpha)
        if scheduler is not None:
            scheduler.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        te = evaluate(model, test_loader, device, amp)
        rec = {"epoch": epoch + 1, "lr": lr, "train_loss": tr["loss"], "train_acc": tr["acc"],
               "test_loss": te["loss"], "test_acc": te["acc"], "epoch_time_s": time.time() - t0}
        history.append(rec)
        print(f"ep {epoch + 1:3d}/{epochs} lr {lr:.4g} | train {tr['loss']:.3f} / {tr['acc']:.2f}% "
              f"| test {te['loss']:.3f} / {te['acc']:.2f}% | {rec['epoch_time_s']:.1f}s", flush=True)
        if on_epoch_end is not None:
            on_epoch_end(epoch, history, scaler)
    peak = torch.cuda.max_memory_allocated() / 1024**2 if device.type == "cuda" else None
    return history, peak
