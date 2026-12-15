import torch
from torch import nn


def fake_quantize_per_tensor(x, bits):
    if bits <= 0:
        return x
    levels = 2 ** (bits - 1) - 1
    scale = x.detach().abs().amax().clamp(min=1e-8) / levels
    quantized = torch.clamp(torch.round(x / scale), -levels, levels) * scale
    return x + (quantized - x).detach()


def fake_quantize_per_channel(x, bits):
    if bits <= 0:
        return x
    levels = 2 ** (bits - 1) - 1
    if x.ndim != 2:
        return fake_quantize_per_tensor(x, bits)
    flat = x.detach().abs().amax(dim=1, keepdim=True).clamp(min=1e-8) / levels
    quantized = torch.clamp(torch.round(x / flat), -levels, levels) * flat
    return x + (quantized - x).detach()


class QuantLinear(nn.Module):
    def __init__(self, in_features, out_features, weight_bits=0, activation_bits=0):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.weight_bits = weight_bits
        self.activation_bits = activation_bits

    def forward(self, x):
        weight = fake_quantize_per_channel(self.linear.weight, self.weight_bits)
        inp = fake_quantize_per_tensor(x, self.activation_bits)
        return nn.functional.linear(inp, weight, self.linear.bias)


def make_mlp(widths, weight_bits=0, activation_bits=0, final=False):
    layers = []
    dims = widths
    for index in range(len(dims) - 1):
        layers.append(
            QuantLinear(dims[index], dims[index + 1], weight_bits, activation_bits)
        )
        if final or index < len(dims) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class DeepSets(nn.Module):
    def __init__(
        self,
        input_dim,
        phi=(64, 64, 64),
        rho=(32, 32),
        num_classes=3,
        weight_bits=0,
        activation_bits=0,
    ):
        super().__init__()
        phi_widths = (input_dim,) + tuple(phi)
        self.phi = make_mlp(phi_widths, weight_bits, activation_bits)
        rho_widths = (phi[-1],) + tuple(rho) + (num_classes,)
        self.rho = make_mlp(rho_widths, weight_bits, activation_bits, final=True)
        self.num_classes = num_classes

    def forward(self, x, mask):
        batch, particles, features = x.shape
        h = self.phi(x.reshape(batch * particles, features))
        h = h.reshape(batch, particles, -1)
        h = h * mask.unsqueeze(-1).to(h.dtype)
        aggregated = h.sum(dim=1)
        return self.rho(aggregated)

    def mac_count(self, particles):
        total = 0
        for module in self.phi:
            if isinstance(module, QuantLinear):
                total += particles * module.linear.in_features * module.linear.out_features
        for module in self.rho:
            if isinstance(module, QuantLinear):
                total += module.linear.in_features * module.linear.out_features
        return int(total)


class TransformerTeacher(nn.Module):
    def __init__(
        self,
        input_dim,
        num_classes=3,
        d_model=128,
        nhead=4,
        layers=4,
        dim_feedforward=256,
    ):
        super().__init__()
        self.input_projection = nn.Linear(input_dim, d_model)
        self.input_norm = nn.LayerNorm(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=layers)
        self.head = nn.Sequential(
            nn.Linear(2 * d_model + 1, d_model),
            nn.ReLU(),
            nn.Linear(d_model, num_classes),
        )
        self.num_classes = num_classes

    def forward(self, x, mask):
        h = self.input_norm(self.input_projection(x))
        encoded = self.encoder(h, src_key_padding_mask=~mask)
        weights = mask.unsqueeze(-1).to(h.dtype)
        count = weights.sum(dim=1).clamp(min=1.0)
        mean_pooled = (encoded * weights).sum(dim=1) / count
        max_masked = encoded.masked_fill(~mask.unsqueeze(-1), -1e9)
        max_pooled = max_masked.amax(dim=1)
        pooled = torch.cat([mean_pooled, max_pooled, torch.log(count)], dim=1)
        return self.head(pooled)

    def mac_count(self, particles):
        d = self.input_projection.out_features
        in_f = self.input_projection.in_features
        total = particles * in_f * d
        for layer in self.encoder.layers:
            ff = layer.linear2.out_features
            total += 4 * particles * d * d
            total += particles * particles * d
            total += 2 * particles * d * ff
        for module in self.head:
            if isinstance(module, nn.Linear):
                total += module.in_features * module.out_features
        return int(total)
