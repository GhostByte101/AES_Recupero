"""Neural models for ASCAD (Abdullah). All take input of shape (B, 700) and return logits (B, 256).

make_mlp()                      : ASCAD-paper MLP (6 x 200, ReLU)
make_cnn(pool="flatten")        : standard CNN_best (5 conv blocks, flatten, 2 x 4096 dense)
make_cnn(pool="global")         : same conv backbone, global average pooling instead of flatten
random_shift(x, max_shift)      : training-time shift augmentation (use on training batches ONLY)

Improved CNN = make_cnn("global") + random_shift augmentation.
The dense head (4096, 4096) is identical for flatten and global, so the ablation changes only the pooling."""
import torch
import torch.nn as nn


class Unsqueeze(nn.Module):
    def forward(self, x):
        return x.unsqueeze(1)          # (B, L) -> (B, 1, L) for Conv1d


def make_mlp(in_len=700, nodes=200, n_layers=6, classes=256):
    layers, c = [], in_len
    for _ in range(n_layers):
        layers += [nn.Linear(c, nodes), nn.ReLU()]
        c = nodes
    return nn.Sequential(*layers, nn.Linear(c, classes))


def make_cnn(pool="flatten", in_len=700, classes=256, filters=(64, 128, 256, 512, 512),
             kernel=11, dense=4096):
    assert pool in ("flatten", "global")
    layers, c = [Unsqueeze()], 1
    for f in filters:
        layers += [nn.Conv1d(c, f, kernel, padding=kernel // 2), nn.ReLU(), nn.AvgPool1d(2)]
        c = f
    body = nn.Sequential(*layers)
    if pool == "global":
        pool_layer, head_in = nn.AdaptiveAvgPool1d(1), c
    else:
        with torch.no_grad():
            head_in = body(torch.zeros(1, in_len)).numel()   # 512 * 21 for 700 samples
        pool_layer = nn.Identity()
    return nn.Sequential(body, pool_layer, nn.Flatten(),
                         nn.Linear(head_in, dense), nn.ReLU(),
                         nn.Linear(dense, dense), nn.ReLU(),
                         nn.Linear(dense, classes))


def make_model(name, pool="flatten"):
    if name == "mlp":
        return make_mlp()
    if name in ("cnn", "cnn_improved"):
        return make_cnn(pool)
    raise ValueError(name)


def random_shift(x, max_shift):
    """Shift each trace in the batch by an independent random integer in [-max_shift, max_shift],
    zero-padding the gap (traces are standardized, so 0 is the mean). x: (B, L) on any device."""
    if max_shift <= 0:
        return x
    B, L = x.shape
    s = torch.randint(-max_shift, max_shift + 1, (B, 1), device=x.device)
    idx = torch.arange(L, device=x.device)[None, :] + s
    valid = (idx >= 0) & (idx < L)
    return torch.gather(x, 1, idx.clamp(0, L - 1)) * valid
