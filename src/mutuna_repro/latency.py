import itertools
import math
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class LatencyParams:
    block_m: int = 4
    block_k: int = 8
    block_n: int = 8
    mac_per_cycle_int8: int = 256
    cycles_per_block: tuple = (("int8", 1), ("int4", 1), ("int16", 2), ("bf16", 2), ("fp32", 4))
    l_epi: int = 8
    l_o: int = 40
    l_init: int = 30
    l_cas_gap: int = 6
    l_cas_hop: int = 1
    l_bias_relu: int = 6
    dma_bits_per_cycle: int = 32
    freq_ghz: float = 1.25
    tiles_m: int = 8
    tiles_n: int = 38
    plio: int = 8

    def block_cycles(self, dtype):
        return dict(self.cycles_per_block)[dtype]


def ceil_div(a, b):
    return -(-int(a) // int(b))


def j_windows(p_m, p_n, params):
    return ceil_div(p_m * p_n, 4 * params.block_m * params.block_n)


def single_aie_cycles(p_m, p_k, p_n, dtype, params, bias_relu=False):
    l_j = 4 * ceil_div(p_k, params.block_k) * params.block_cycles(dtype) + params.l_epi
    if bias_relu:
        l_j += params.l_bias_relu
    return j_windows(p_m, p_n, params) * l_j + params.l_o


def array_layer_cycles(m_dim, k_dim, n_dim, a_part, b_part, c_part, dtype, params, bias_relu=False):
    p_m = m_dim // a_part
    p_k = k_dim // b_part
    p_n = n_dim // c_part
    l_j = 4 * ceil_div(p_k, params.block_k) * params.block_cycles(dtype) + params.l_epi + params.l_cas_hop
    if bias_relu:
        l_j += params.l_bias_relu
    loops = j_windows(p_m, p_n, params) + b_part - 1
    return loops * l_j + params.l_o


def dma_cycles(num_elements, bits_per_element, distance, params):
    bits = num_elements * bits_per_element
    return params.l_init + ceil_div(bits, params.dma_bits_per_cycle) + 4 * distance


def cascade_cycles(params):
    return params.l_cas_gap


def dtype_bits(dtype):
    return {"int8": 8, "int4": 4, "int16": 16, "bf16": 16, "fp32": 32}[dtype]


def powers_of_two_up_to(limit):
    values = []
    value = 1
    while value <= limit:
        values.append(value)
        value *= 2
    return values


def valid_partitions(m_dim, k_dim, n_dim, params):
    results = []
    for a_part in powers_of_two_up_to(max(1, m_dim)):
        if m_dim % a_part != 0:
            continue
        p_m = m_dim // a_part
        if m_dim >= params.block_m and p_m < params.block_m:
            continue
        for b_part in powers_of_two_up_to(max(1, k_dim)):
            if k_dim % b_part != 0:
                continue
            if b_part > params.tiles_n:
                continue
            p_k = k_dim // b_part
            if k_dim >= params.block_k and p_k < params.block_k:
                continue
            for c_part in powers_of_two_up_to(max(1, n_dim)):
                if n_dim % c_part != 0:
                    continue
                if a_part * c_part > params.tiles_m:
                    continue
                p_n = n_dim // c_part
                if n_dim >= params.block_n and p_n < params.block_n:
                    continue
                results.append((a_part, b_part, c_part))
    return results


def best_mapping(m_dim, k_dim, n_dim, dtype, params, previous=None, force_cascade=False, bias_relu=True):
    best = None
    for a_part, b_part, c_part in valid_partitions(m_dim, k_dim, n_dim, params):
        if force_cascade:
            if previous is None:
                if c_part != 1:
                    continue
            elif a_part != previous[0] or c_part != 1 or previous[2] != 1:
                continue
        compute = array_layer_cycles(
            m_dim, k_dim, n_dim, a_part, b_part, c_part, dtype, params, bias_relu=bias_relu
        )
        mapping = (a_part, b_part, c_part)
        slice_elements = (m_dim // a_part) * (k_dim // b_part)
        if previous is None:
            comm = dma_cycles(slice_elements, dtype_bits(dtype), 1, params)
        elif force_cascade and a_part == previous[0] and c_part == 1 and previous[2] == 1:
            comm = cascade_cycles(params)
        else:
            comm = dma_cycles(slice_elements, dtype_bits(dtype), distance_between(previous, mapping, params), params)
        tiles = a_part * b_part * c_part
        candidate = (compute + comm, tiles, mapping, compute)
        if best is None or candidate < best:
            best = candidate
    if best is None:
        return None
    return (best[3], best[1], best[2])


def distance_between(prev_mapping, mapping, params):
    prev_rows = prev_mapping[0] * prev_mapping[2]
    rows = mapping[0] * mapping[2]
    return abs(prev_rows - rows) + mapping[1] + prev_mapping[1]


def estimate_sequence(layers, dtype, params, mode):
    mappings = []
    total = 0
    previous = None
    for index, (m_dim, k_dim, n_dim) in enumerate(layers):
        best = None
        if mode == "cascade":
            best = best_mapping(m_dim, k_dim, n_dim, dtype, params, previous=previous, force_cascade=True)
        if best is None:
            best = best_mapping(m_dim, k_dim, n_dim, dtype, params)
        if best is None:
            return None
        compute, tiles, mapping = best
        total += compute
        comm_cycles = 0
        comm_mode = "none"
        if index > 0:
            if mode == "cascade" and mapping[0] == previous[0] and mapping[2] == 1 and previous[2] == 1:
                comm_cycles = cascade_cycles(params)
                comm_mode = "cascade"
            else:
                slice_elements = (m_dim // mapping[0]) * (k_dim // mapping[1])
                comm_cycles = dma_cycles(slice_elements, dtype_bits(dtype), distance_between(previous, mapping, params), params)
                comm_mode = "dma"
            total += comm_cycles
        mappings.append(
            {
                "layer": [m_dim, k_dim, n_dim],
                "mapping": list(mapping),
                "tiles": tiles,
                "compute_cycles": compute,
                "comm_cycles_from_previous": comm_cycles,
                "comm_mode_from_previous": comm_mode,
            }
        )
        previous = mapping
    first_mapping = mappings[0]["mapping"]
    first_m, first_k, first_n = layers[0]
    input_slice = (first_m // first_mapping[0]) * (first_k // first_mapping[1])
    total += dma_cycles(input_slice, dtype_bits(dtype), 1, params)
    last_mapping = mappings[-1]["mapping"]
    last_m, last_k, last_n = layers[-1]
    output_slice = (last_m // last_mapping[0]) * (last_n // last_mapping[2])
    total += dma_cycles(output_slice, dtype_bits(dtype), 1, params)
    return {
        "cycles": int(total),
        "ns": float(total / params.freq_ghz),
        "seconds": float(total / (params.freq_ghz * 1e9)),
        "mappings": mappings,
        "mode": mode,
        "dtype": dtype,
    }


def deepsets_layers(max_particles, input_dim, phi, rho, num_classes=3):
    layers = []
    prev = input_dim
    for width in phi:
        layers.append((max_particles, prev, width))
        prev = width
    layers.append((1, max_particles, prev))
    for width in rho:
        layers.append((1, prev, width))
        prev = width
    layers.append((1, prev, num_classes))
    return layers


EXAMPLE_32_DMA_CYCLES = 32 + max(64, 128) + 128
EXAMPLE_32_CASCADE_CYCLES = 32 + 8 + 8


def synthetic_mlp_sweep(params):
    rows = []
    for size in (32, 64):
        for count in (2, 4, 8, 12):
            layers = [(size, size, size)] * count
            cascade = estimate_sequence(layers, "int8", params, "cascade")
            dma = estimate_sequence(layers, "int8", params, "dma")
            if cascade is None or dma is None:
                continue
            rows.append(
                {
                    "size": size,
                    "layers": count,
                    "cascade_ns": cascade["ns"],
                    "dma_ns": dma["ns"],
                    "speedup_cascade_vs_dma": dma["ns"] / cascade["ns"],
                }
            )
    return rows


def realistic_workloads():
    return [
        {"name": "JSC-M", "layers": [(64, 16, 64), (64, 64, 32), (64, 32, 32), (64, 32, 32), (64, 32, 5)]},
        {"name": "JSC-XL", "layers": [(64, 16, 128), (64, 128, 64), (64, 64, 64), (64, 64, 64), (64, 64, 5)]},
        {"name": "JSC-XL-d", "layers": [(64, 16, 128), (64, 128, 128), (64, 128, 64), (64, 64, 64), (64, 64, 64), (64, 64, 64), (64, 64, 64), (64, 64, 5)]},
        {"name": "DeepSets-32", "layers": deepsets_layers(32, 21, (32, 32, 32), (32,), 10)},
        {"name": "DeepSets-64", "layers": deepsets_layers(64, 21, (64, 64, 64), (64,), 10)},
        {"name": "DeepSets-32-d", "layers": deepsets_layers(32, 21, (32, 32, 32, 32, 32), (32,), 10)},
        {"name": "DeepSets-64-d", "layers": deepsets_layers(64, 21, (64, 64, 64, 64, 64), (64,), 10)},
    ]


def sensitivity_sweep():
    rows = []
    for l_o in (0, 40, 100):
        for l_epi in (0, 8, 24):
            for fp32_cycles in (2, 4, 8):
                params = LatencyParams(
                    l_o=l_o,
                    l_epi=l_epi,
                    cycles_per_block=(("int8", 1), ("int4", 1), ("int16", 2), ("bf16", 2), ("fp32", fp32_cycles)),
                )
                baseline_layers = deepsets_layers(128, 17, (64, 64, 64), (32, 32), 3)
                final_layers = deepsets_layers(64, 17, (64, 64, 64), (32, 32), 3)
                baseline = estimate_sequence(baseline_layers, "fp32", params, "dma")
                final = estimate_sequence(final_layers, "int8", params, "cascade")
                if baseline is None or final is None:
                    continue
                rows.append(
                    {
                        "l_o": l_o,
                        "l_epi": l_epi,
                        "fp32_cycles_per_block": fp32_cycles,
                        "baseline_ns": baseline["ns"],
                        "final_ns": final["ns"],
                        "speedup": baseline["ns"] / final["ns"],
                    }
                )
    return rows


def calibration_search():
    best = None
    baseline_layers = deepsets_layers(128, 17, (64, 64, 64), (32, 32), 3)
    final_layers = deepsets_layers(64, 17, (64, 64, 64), (32, 32), 3)
    for l_o, l_epi, l_init, fp32_cycles in itertools.product(
        (0, 25, 50, 100, 200, 400),
        (0, 4, 8, 16, 32, 64),
        (0, 25, 50, 100, 200),
        (2, 4, 8, 16),
    ):
        params = LatencyParams(
            l_o=l_o,
            l_epi=l_epi,
            l_init=l_init,
            cycles_per_block=(("int8", 1), ("int4", 1), ("int16", 2), ("bf16", 2), ("fp32", fp32_cycles)),
        )
        baseline = estimate_sequence(baseline_layers, "fp32", params, "dma")
        final = estimate_sequence(final_layers, "int8", params, "cascade")
        if baseline is None or final is None:
            continue
        error = abs(math.log(baseline["ns"] / 12000.0)) + abs(math.log(final["ns"] / 840.0))
        candidate = {
            "l_o": l_o,
            "l_epi": l_epi,
            "l_init": l_init,
            "fp32_cycles_per_block": fp32_cycles,
            "baseline_ns": baseline["ns"],
            "final_ns": final["ns"],
            "speedup": baseline["ns"] / final["ns"],
            "log_error_sum": error,
        }
        if best is None or error < best["log_error_sum"]:
            best = candidate
    return best


def single_aie_table(params):
    shapes = [(16, 16, 16), (32, 32, 32), (64, 64, 64), (8, 32, 32), (8, 64, 64), (8, 128, 128)]
    rows = []
    paper = {
        (16, 16, 16): 31.2,
        (32, 32, 32): 129.6,
        (64, 64, 64): 868.0,
        (8, 32, 32): 45.6,
        (8, 64, 64): 123.2,
        (8, 128, 128): 438.4,
    }
    for shape in shapes:
        cycles = single_aie_cycles(shape[0], shape[1], shape[2], "int8", params)
        ns = cycles / params.freq_ghz
        ideal_cycles = shape[0] * shape[1] * shape[2] / params.mac_per_cycle_int8
        rows.append(
            {
                "shape": list(shape),
                "predicted_ns": ns,
                "predicted_cycles": cycles,
                "ideal_utilisation": ideal_cycles / cycles,
                "paper_ns": paper[shape],
            }
        )
    return rows


def particle_threshold_rows(params):
    rows = []
    for particles in (16, 32, 64, 128):
        layers = deepsets_layers(particles, 17, (64, 64, 64), (32, 32), 3)
        estimate = estimate_sequence(layers, "int8", params, "cascade")
        if estimate is None:
            continue
        rows.append(
            {
                "particles": particles,
                "predicted_ns": estimate["ns"],
                "cycles": estimate["cycles"],
            }
        )
    return rows


def run_latency_analysis():
    params = LatencyParams()
    baseline_layers = deepsets_layers(128, 17, (64, 64, 64), (32, 32), 3)
    final_layers = deepsets_layers(64, 17, (64, 64, 64), (32, 32), 3)
    baseline_dma_fp32 = estimate_sequence(baseline_layers, "fp32", params, "dma")
    final_cascade_int8 = estimate_sequence(final_layers, "int8", params, "cascade")
    final_dma_int8 = estimate_sequence(final_layers, "int8", params, "dma")
    realistic = []
    for workload in realistic_workloads():
        cascade = estimate_sequence(workload["layers"], "int8", params, "cascade")
        dma = estimate_sequence(workload["layers"], "int8", params, "dma")
        if cascade is None or dma is None:
            continue
        realistic.append(
            {
                "name": workload["name"],
                "cascade_ns": cascade["ns"],
                "dma_ns": dma["ns"],
                "speedup": dma["ns"] / cascade["ns"],
            }
        )
    synthetic = synthetic_mlp_sweep(params)
    def mean_speedup(rows):
        if not rows:
            return None
        return float(sum(row["speedup_cascade_vs_dma"] for row in rows) / len(rows))
    return {
        "params": {
            "block": [params.block_m, params.block_k, params.block_n],
            "l_epi": params.l_epi,
            "l_o": params.l_o,
            "l_init": params.l_init,
            "l_cas_gap": params.l_cas_gap,
            "freq_ghz": params.freq_ghz,
            "tiles": [params.tiles_m, params.tiles_n],
            "plio": params.plio,
        },
        "worked_example_32cube": {
            "dma_cycles_paper_arithmetic": EXAMPLE_32_DMA_CYCLES,
            "cascade_cycles_paper_arithmetic": EXAMPLE_32_CASCADE_CYCLES,
            "speedup": EXAMPLE_32_DMA_CYCLES / EXAMPLE_32_CASCADE_CYCLES,
        },
        "single_aie": single_aie_table(params),
        "baseline_fp32_dma_128p": baseline_dma_fp32,
        "final_int8_cascade_64p": final_cascade_int8,
        "final_int8_dma_64p": final_dma_int8,
        "baseline_to_final_speedup": (
            baseline_dma_fp32["ns"] / final_cascade_int8["ns"]
            if baseline_dma_fp32 and final_cascade_int8
            else None
        ),
        "cascade_vs_dma_final_speedup": (
            final_dma_int8["ns"] / final_cascade_int8["ns"]
            if final_dma_int8 and final_cascade_int8
            else None
        ),
        "synthetic_mlps": synthetic,
        "synthetic_mean_speedup": mean_speedup(synthetic),
        "realistic_workloads": realistic,
        "realistic_mean_speedup": (
            float(sum(row["speedup"] for row in realistic) / len(realistic)) if realistic else None
        ),
        "sensitivity": sensitivity_sweep(),
        "calibration_best_fit_to_paper_anchors": calibration_search(),
        "particle_threshold": particle_threshold_rows(params),
    }
