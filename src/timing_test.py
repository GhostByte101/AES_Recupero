"""Day-1 timing test (Abdullah). Needs no ASCAD data, only a CUDA GPU.
    python timing_test.py
Benchmarks the paper-sized CNN (CNN_best) with and without bfloat16 autocast and prints
ms/step, estimated seconds/epoch, peak VRAM and parameter count. Record these numbers:
they decide mixed precision and how many seeds are affordable."""
import time
import torch, torch.nn as nn


def cnn_best():
    layers, c = [], 1
    for f in (64, 128, 256, 512, 512):
        layers += [nn.Conv1d(c, f, 11, padding=5), nn.ReLU(), nn.AvgPool1d(2)]
        c = f
    return nn.Sequential(*layers, nn.Flatten(),
                         nn.Linear(512 * 21, 4096), nn.ReLU(),
                         nn.Linear(4096, 4096), nn.ReLU(),
                         nn.Linear(4096, 256))


def bench(amp, batch=200, steps=50, steps_per_epoch=225):
    dev = "cuda"
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    m = cnn_best().to(dev)
    opt = torch.optim.RMSprop(m.parameters(), 1e-5)
    x = torch.randn(batch, 1, 700, device=dev)
    y = torch.randint(0, 256, (batch,), device=dev)

    def step():
        opt.zero_grad()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            loss = nn.functional.cross_entropy(m(x), y)
        loss.backward()
        opt.step()

    for _ in range(10):          # warm-up
        step()
    torch.cuda.synchronize(); t = time.time()
    for _ in range(steps):
        step()
    torch.cuda.synchronize()
    s = (time.time() - t) / steps
    print(f"[autocast={'ON ' if amp else 'OFF'}] {s*1000:.0f} ms/step -> ~{s*steps_per_epoch:.0f} s/epoch "
          f"(~{s*steps_per_epoch*75/60:.0f} min for 75 epochs) | "
          f"peak VRAM {torch.cuda.max_memory_allocated()/1e9:.2f} GB | "
          f"params {sum(p.numel() for p in m.parameters())/1e6:.1f} M")


if __name__ == "__main__":
    assert torch.cuda.is_available(), "CUDA not available: fix the PyTorch/driver install first"
    print("GPU:", torch.cuda.get_device_name(0),
          f"({torch.cuda.get_device_properties(0).total_memory/1e9:.1f} GB)")
    major, minor = torch.cuda.get_device_capability(0)
    print(f"compute capability {major}.{minor}; arch list in this PyTorch build: {torch.cuda.get_arch_list()}")
    bench(False)
    if major >= 8:               # bfloat16 is natively supported from Ampere (8.0) onward
        bench(True)
    else:
        print("[autocast=ON ] skipped: this GPU has no native bfloat16 (pre-Ampere). Use fp32 for everything.")
