#!/usr/bin/env python3
"""Convert incoai/Qwen4-35B-A3B-DFlash2 safetensors checkpoint to Malm GGUF v3.

Pure Python + NumPy (zero torch / safetensors dependency).
Run with:
    uv run --with numpy tools/convert_dflash2.py \\
        /Users/helge/code/malm/models/Qwen4-35B-A3B-DFlash2 \\
        -o /Users/helge/code/malm/models/Qwen4-35B-A3B-DFlash2/dflash2-q4_k.gguf

Or run self-test verifying exact byte compatibility with metal/kernels.metal:
    uv run --with numpy tools/convert_dflash2.py --self-test
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

try:
    import numpy as np
except ImportError:
    sys.stderr.write(
        "error: numpy is required. Run via: uv run --with numpy tools/convert_dflash2.py ...\n"
    )
    sys.exit(1)

# ---------------------------------------------------------------------------
# GGUF v3 Constants (exact match to gguf_loader.blood & llama.cpp)
# ---------------------------------------------------------------------------

GGUF_MAGIC = 0x46554747  # "GGUF" little-endian
GGUF_VERSION = 3
GGUF_DEFAULT_ALIGNMENT = 32

# GGUF metadata value types
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9

# GGML tensor element types (match gguf_loader.blood ggml_type_name)
GGML_TYPE_F32 = 0
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q4_K = 12
GGML_TYPE_I32 = 26

GGML_TYPE_NAME = {
    GGML_TYPE_F32: "F32",
    GGML_TYPE_Q8_0: "Q8_0",
    GGML_TYPE_Q4_K: "Q4_K",
    GGML_TYPE_I32: "I32",
}

# Narrow vocabulary slicing defaults for Qwen4-35B-A3B-DFlash2 codebooks:
# [0 .. 95744) U [248000 .. 248320) = 96,064 rows
DEFAULT_NARROW_BASE_VOCAB = 95744
DEFAULT_NARROW_SPEC_START = 248000
DEFAULT_NARROW_SPEC_COUNT = 320

_CODEBOOK_NAMES = (
    "candidate_selector.predecessor_codebook",
    "candidate_selector.successor_codebook",
)

# Tensors that must remain exact Q8_0 (sensitive small projections & codebooks)
_Q8_EXACT_SUFFIXES = (
    "kernel_projection.weight",
    "hidden_projection.weight",
    "predecessor_codebook",
    "successor_codebook",
)

# Tensors that must remain exact F32 (1D norms and 3D base_kernel)
_F32_SUFFIXES = (
    "base_kernel",
    "hidden_norm.weight",
    "norm.weight",
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
    "q_norm.weight",
    "k_norm.weight",
)


# ---------------------------------------------------------------------------
# Safetensors Reader (zero-dependency)
# ---------------------------------------------------------------------------

def read_safetensors_header(path: Path) -> Tuple[int, Dict[str, Any]]:
    with path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
    header.pop("__metadata__", None)
    return 8 + header_len, header


def load_safetensor_array(
    f, data_base: int, entry: Dict[str, Any]
) -> np.ndarray:
    dtype_str = entry["dtype"]
    shape = tuple(entry["shape"])
    off0, off1 = entry["data_offsets"]
    f.seek(data_base + off0)
    raw = f.read(off1 - off0)

    if dtype_str == "BF16":
        u16 = np.frombuffer(raw, dtype=np.uint16)
        u32 = u16.astype(np.uint32) << np.uint32(16)
        arr = u32.view(np.float32).reshape(shape)
        return np.ascontiguousarray(arr)
    if dtype_str == "F32":
        return np.ascontiguousarray(np.frombuffer(raw, dtype=np.float32).reshape(shape))
    if dtype_str == "F16":
        return np.ascontiguousarray(
            np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
        )
    if dtype_str == "I64":
        return np.ascontiguousarray(np.frombuffer(raw, dtype=np.int64).reshape(shape))
    if dtype_str == "I32":
        return np.ascontiguousarray(np.frombuffer(raw, dtype=np.int32).reshape(shape))
    raise ValueError(f"Unsupported safetensors dtype: {dtype_str}")


# ---------------------------------------------------------------------------
# Narrow Vocabulary Helper
# ---------------------------------------------------------------------------

def slice_narrow_codebook(
    arr: np.ndarray,
    base_vocab: int = DEFAULT_NARROW_BASE_VOCAB,
    spec_start: int = DEFAULT_NARROW_SPEC_START,
    spec_count: int = DEFAULT_NARROW_SPEC_COUNT,
) -> np.ndarray:
    """Slice [V, rank] codebook to [0..base_vocab) U [spec_start..spec_start+spec_count)."""
    assert arr.ndim == 2, f"Expected 2D codebook, got shape {arr.shape}"
    v = arr.shape[0]
    assert base_vocab <= spec_start and spec_start + spec_count <= v, (
        f"Invalid narrow slice ({base_vocab}, {spec_start}, {spec_count}) for vocab={v}"
    )
    out = np.empty((base_vocab + spec_count, arr.shape[1]), dtype=arr.dtype)
    out[:base_vocab] = arr[:base_vocab]
    out[base_vocab:] = arr[spec_start : spec_start + spec_count]
    return np.ascontiguousarray(out)


# ---------------------------------------------------------------------------
# Quantization Policy
# ---------------------------------------------------------------------------

def choose_ggml_type(
    name: str,
    src_dtype: str,
    shape: Tuple[int, ...],
    quant: str = "q4_k",
    kv_q8: bool = True,
) -> int:
    if src_dtype in ("I64", "I32"):
        return GGML_TYPE_I32
    if quant == "f32":
        return GGML_TYPE_F32
    if len(shape) == 1 or any(name.endswith(s) for s in _F32_SUFFIXES):
        return GGML_TYPE_F32

    ne0 = shape[-1]
    if any(name.endswith(s) for s in _Q8_EXACT_SUFFIXES):
        assert ne0 % 32 == 0, f"Q8_0 tensor {name} ne0={ne0} not multiple of 32"
        return GGML_TYPE_Q8_0

    if kv_q8 and (name.endswith("self_attn.k_proj.weight") or name.endswith("self_attn.v_proj.weight")):
        assert ne0 % 32 == 0
        return GGML_TYPE_Q8_0

    if quant == "q4_k" and (ne0 % 256 == 0):
        return GGML_TYPE_Q4_K
    if ne0 % 32 == 0:
        return GGML_TYPE_Q8_0
    return GGML_TYPE_F32


# ---------------------------------------------------------------------------
# Q8_0 Encoder & Dequantizer (exact match to metal/kernels.metal block_q8_0)
# ---------------------------------------------------------------------------

def encode_q8_0(x: np.ndarray) -> bytes:
    """Encode float32 array (contiguous, total elements multiple of 32) to GGML Q8_0."""
    xf = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, 32)
    n_blocks = xf.shape[0]
    amax = np.max(np.abs(xf), axis=1)
    d_f16 = (amax / 127.0).astype(np.float16)
    d_f32 = d_f16.astype(np.float32)

    inv_d = np.where(d_f32 > 0.0, 1.0 / np.where(d_f32 > 0.0, d_f32, 1.0), 0.0)
    qs = np.clip(np.rint(xf * inv_d[:, None]), -127.0, 127.0).astype(np.int8)

    # Pack into 34-byte blocks: [half d (2B), int8 qs[32] (32B)]
    out = np.empty((n_blocks, 34), dtype=np.uint8)
    out[:, 0:2] = d_f16.view(np.uint8).reshape(n_blocks, 2)
    out[:, 2:34] = qs.view(np.uint8)
    return out.tobytes()


def dequant_q8_0(raw: bytes, n_elems: int) -> np.ndarray:
    n_blocks = n_elems // 32
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(n_blocks, 34)
    d = np.ascontiguousarray(buf[:, 0:2]).view(np.float16).astype(np.float32).reshape(n_blocks, 1)
    qs = buf[:, 2:34].view(np.int8).astype(np.float32)
    return (d * qs).reshape(n_elems)


# ---------------------------------------------------------------------------
# Q4_K Encoder & Dequantizer (exact match to metal/kernels.metal block_q4_K)
# ---------------------------------------------------------------------------

def _fit_q4k_subblocks(x8: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Vectorized least-squares scale & min fit for 32-element sub-blocks.

    x8: [N_superblocks, 8, 32] float32.
    Returns (scales, mins) each [N_superblocks, 8] float32 >= 0,
    where reconstructed values are scale * q - m with q in {0..15}.
    """
    w = x8 * x8
    w_sum = np.sum(w, axis=-1)
    zero_mask = w_sum <= 1e-30
    w = np.where(zero_mask[..., None], 1.0, w)
    w_sum = np.where(zero_mask, 32.0, w_sum)

    xmin = np.minimum(0.0, np.min(x8, axis=-1))
    xmax = np.max(x8, axis=-1)
    span = xmax - xmin

    scale = np.where(span > 1e-30, span / 15.0, 0.0)
    m = -xmin

    sum_wx = np.sum(w * x8, axis=-1)
    for _ in range(2):
        inv_s = np.where(scale > 1e-30, 1.0 / np.where(scale > 1e-30, scale, 1.0), 0.0)
        q = np.clip(np.rint((x8 + m[..., None]) * inv_s[..., None]), 0.0, 15.0)
        sum_wq = np.sum(w * q, axis=-1)
        sum_wqq = np.sum(w * q * q, axis=-1)
        sum_wqx = np.sum(w * q * x8, axis=-1)

        det = w_sum * sum_wqq - sum_wq * sum_wq
        valid = det > 1e-20
        safe_det = np.where(valid, det, 1.0)
        new_scale = (w_sum * sum_wqx - sum_wq * sum_wx) / safe_det
        new_xmin = (sum_wqq * sum_wx - sum_wq * sum_wqx) / safe_det

        clamped = new_xmin > 0.0
        new_xmin = np.where(clamped, 0.0, new_xmin)
        new_scale = np.where(
            clamped & (sum_wqq > 1e-20),
            sum_wqx / np.where(sum_wqq > 1e-20, sum_wqq, 1.0),
            new_scale,
        )
        new_scale = np.maximum(new_scale, 0.0)

        scale = np.where(valid, new_scale, scale)
        m = np.where(valid, -new_xmin, m)

    return scale.astype(np.float32), m.astype(np.float32)


def encode_q4_k(x: np.ndarray) -> bytes:
    """Encode float32 array (contiguous, total elements multiple of 256) to GGML Q4_K."""
    xf = np.ascontiguousarray(x, dtype=np.float32)
    n_elems = xf.size
    assert n_elems % 256 == 0, f"Q4_K requires multiple of 256 elems, got {n_elems}"
    n_sb = n_elems // 256
    x8 = xf.reshape(n_sb, 8, 32)

    chunk_sb = 16384
    out = np.empty((n_sb, 144), dtype=np.uint8)

    for s0 in range(0, n_sb, chunk_sb):
        s1 = min(s0 + chunk_sb, n_sb)
        xc = x8[s0:s1]
        nc = s1 - s0

        scales, mins = _fit_q4k_subblocks(xc)

        max_sc = np.max(scales, axis=1)
        max_mn = np.max(mins, axis=1)

        d_f16 = (max_sc / 63.0).astype(np.float16)
        dmin_f16 = (max_mn / 63.0).astype(np.float16)
        d_f32 = d_f16.astype(np.float32)
        dmin_f32 = dmin_f16.astype(np.float32)

        inv_d = np.where(d_f32 > 0.0, 1.0 / np.where(d_f32 > 0.0, d_f32, 1.0), 0.0)
        inv_dmin = np.where(
            dmin_f32 > 0.0, 1.0 / np.where(dmin_f32 > 0.0, dmin_f32, 1.0), 0.0
        )

        sc_q = np.clip(np.rint(scales * inv_d[:, None]), 0, 63).astype(np.uint8)
        mn_q = np.clip(np.rint(mins * inv_dmin[:, None]), 0, 63).astype(np.uint8)

        d_eff = d_f32[:, None] * sc_q.astype(np.float32)
        m_eff = dmin_f32[:, None] * mn_q.astype(np.float32)
        inv_deff = np.where(
            d_eff > 1e-30, 1.0 / np.where(d_eff > 1e-30, d_eff, 1.0), 0.0
        )
        q = np.clip(
            np.rint((xc + m_eff[..., None]) * inv_deff[..., None]), 0, 15
        ).astype(np.uint8)

        blk = out[s0:s1]
        blk[:, 0:2] = d_f16.view(np.uint8).reshape(nc, 2)
        blk[:, 2:4] = dmin_f16.view(np.uint8).reshape(nc, 2)

        sc_bytes = blk[:, 4:16]
        sc_bytes[:, 0:4] = (sc_q[:, 0:4] & 63) | ((sc_q[:, 4:8] >> 4) << 6)
        sc_bytes[:, 4:8] = (mn_q[:, 0:4] & 63) | ((mn_q[:, 4:8] >> 4) << 6)
        sc_bytes[:, 8:12] = (sc_q[:, 4:8] & 0x0F) | ((mn_q[:, 4:8] & 0x0F) << 4)

        qs_bytes = blk[:, 16:144].reshape(nc, 4, 32)
        qs_bytes[:, 0, :] = q[:, 0, :] | (q[:, 1, :] << 4)
        qs_bytes[:, 1, :] = q[:, 2, :] | (q[:, 3, :] << 4)
        qs_bytes[:, 2, :] = q[:, 4, :] | (q[:, 5, :] << 4)
        qs_bytes[:, 3, :] = q[:, 6, :] | (q[:, 7, :] << 4)

    return out.tobytes()


def dequant_q4_k(raw: bytes, n_elems: int) -> np.ndarray:
    """Reference dequantizer using exact get_scale_min_k4 layout from metal/kernels.metal."""
    n_sb = n_elems // 256
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(n_sb, 144)
    d = np.ascontiguousarray(buf[:, 0:2]).view(np.float16).astype(np.float32).reshape(n_sb, 1)
    dmin = np.ascontiguousarray(buf[:, 2:4]).view(np.float16).astype(np.float32).reshape(n_sb, 1)
    sc_b = buf[:, 4:16]

    sc = np.empty((n_sb, 8), dtype=np.float32)
    mn = np.empty((n_sb, 8), dtype=np.float32)
    sc[:, 0:4] = (sc_b[:, 0:4] & 63).astype(np.float32)
    mn[:, 0:4] = (sc_b[:, 4:8] & 63).astype(np.float32)
    sc[:, 4:8] = ((sc_b[:, 8:12] & 0x0F) | ((sc_b[:, 0:4] >> 6) << 4)).astype(np.float32)
    mn[:, 4:8] = ((sc_b[:, 8:12] >> 4) | ((sc_b[:, 4:8] >> 6) << 4)).astype(np.float32)

    qs = buf[:, 16:144].reshape(n_sb, 4, 32)
    out = np.empty((n_sb, 8, 32), dtype=np.float32)
    for p in range(4):
        lo = (qs[:, p, :] & 0x0F).astype(np.float32)
        hi = (qs[:, p, :] >> 4).astype(np.float32)
        out[:, 2 * p, :] = (d * sc[:, 2 * p : 2 * p + 1]) * lo - (dmin * mn[:, 2 * p : 2 * p + 1])
        out[:, 2 * p + 1, :] = (d * sc[:, 2 * p + 1 : 2 * p + 2]) * hi - (dmin * mn[:, 2 * p + 1 : 2 * p + 2])
    return out.reshape(n_elems)


# ---------------------------------------------------------------------------
# Exact Metal Kernel Bit-Level Emulator (for --self-test)
# ---------------------------------------------------------------------------

def metal_gemv_q4_k_exact(w_raw: bytes, x: np.ndarray, K: int, M: int) -> np.ndarray:
    """Bit-exact Python mirror of metal/kernels.metal `gemv_q4_k` (Q4K_F32_ROW macro)."""
    nb = K // 256
    buf = np.frombuffer(w_raw, dtype=np.uint8).reshape(M, nb, 144)
    y = np.zeros(M, dtype=np.float32)
    kmask1, kmask2, kmask3 = 0x3F3F, 0x0F0F, 0xC0C0

    for row in range(M):
        acc = np.float32(0.0)
        for ib in range(nb):
            b = buf[row, ib]
            d = np.frombuffer(b[0:2].tobytes(), dtype=np.float16)[0].astype(np.float32)
            dmin = np.frombuffer(b[2:4].tobytes(), dtype=np.float16)[0].astype(np.float32)
            scales_u16 = np.frombuffer(b[4:16].tobytes(), dtype=np.uint16)
            qs = b[16:144]
            xb = x[ib * 256 : (ib + 1) * 256]

            for iq in (0, 1):
                a0_u = int(scales_u16[iq + 0])
                a2_u = int(scales_u16[iq + 2])
                a4_u = int(scales_u16[iq + 4])
                sc0 = a0_u & kmask1
                sc1 = a2_u & kmask1
                sc2 = (a4_u & kmask2) | ((a0_u & kmask3) >> 2)
                sc3 = ((a4_u >> 4) & kmask2) | ((a2_u & kmask3) >> 2)

                for ir in (0, 1):
                    l0 = 16 * ir
                    q_off = 32 * iq + l0
                    y_off = 64 * iq + l0
                    yl = xb[y_off : y_off + 16]
                    ym = xb[y_off + 32 : y_off + 48]
                    yh = xb[y_off + 128 : y_off + 144]
                    yn = xb[y_off + 160 : y_off + 176]

                    q1 = qs[q_off : q_off + 16]
                    q2 = qs[q_off + 64 : q_off + 80]

                    a0 = float(np.dot(yl, (q1 & 0x0F).astype(np.float32)))
                    a1 = float(np.dot(ym, (q1 & 0xF0).astype(np.float32)))
                    a2 = float(np.dot(yh, (q2 & 0x0F).astype(np.float32)))
                    a3 = float(np.dot(yn, (q2 & 0xF0).astype(np.float32)))

                    p0 = float(sc2 & 0xFF) * a2 + float(sc0 & 0xFF) * a0
                    p1 = float(sc2 >> 8) * a3 + float(sc0 >> 8) * a1
                    pm = (
                        float(sc3 >> 8) * float(np.sum(yn))
                        + float(sc3 & 0xFF) * float(np.sum(yh))
                        + float(sc1 >> 8) * float(np.sum(ym))
                        + float(sc1 & 0xFF) * float(np.sum(yl))
                    )
                    acc = np.float32(acc + d * (0.0625 * p1 + p0) - dmin * pm)
        y[row] = acc
    return y


def metal_gemv_q8_0_exact(w_raw: bytes, x: np.ndarray, K: int, M: int) -> np.ndarray:
    """Bit-exact Python mirror of metal/kernels.metal `gemv_q8_0`."""
    nb = K // 32
    buf = np.frombuffer(w_raw, dtype=np.uint8).reshape(M, nb, 34)
    y = np.zeros(M, dtype=np.float32)
    for row in range(M):
        acc = 0.0
        for ib in range(nb):
            b = buf[row, ib]
            d = float(np.frombuffer(b[0:2].tobytes(), dtype=np.float16)[0].astype(np.float32))
            q = np.frombuffer(b[2:34].tobytes(), dtype=np.int8).astype(np.float32)
            acc += d * float(np.dot(q, x[ib * 32 : (ib + 1) * 32]))
        y[row] = acc
    return y


def run_self_test() -> None:
    print("[self-test] Verifying Q4_K, Q8_0 encoders and narrow-vocab codebook slicing...")
    rng = np.random.default_rng(42)

    # Test Q4_K on realistic DFlash2 weight matrix (M=8, K=2048, mixed scales + zeros + outliers)
    M, K = 8, 2048
    W = rng.standard_normal((M, K)).astype(np.float32) * 0.04
    W[1, 64:96] = 0.0
    W[2, 128:160] += 0.35
    W[3, 192:224] -= 0.40
    x = rng.standard_normal(K).astype(np.float32)

    raw_q4k = encode_q4_k(W)
    assert len(raw_q4k) == M * (K // 256) * 144
    W_deq = dequant_q4_k(raw_q4k, W.size).reshape(M, K)
    y_ref = W_deq @ x
    y_metal = metal_gemv_q4_k_exact(raw_q4k, x, K, M)
    max_diff_q4k = float(np.max(np.abs(y_ref - y_metal)))
    w_max_err_q4k = float(np.max(np.abs(W - W_deq)))
    cos_q4k = float(np.dot(W.ravel(), W_deq.ravel()) / (np.linalg.norm(W) * np.linalg.norm(W_deq)))
    print(
        f"  Q4_K: metal vs dequant max_abs_diff={max_diff_q4k:.3e} | "
        f"weight max_err={w_max_err_q4k:.4e} | cos_sim={cos_q4k:.6f}"
    )
    assert max_diff_q4k < 1e-4, f"Q4_K format mismatch: {max_diff_q4k}"
    assert cos_q4k > 0.996, f"Q4_K quality too low: {cos_q4k}"

    # Test Q8_0 on K=256 (selector codebook shape) and K=2048 (kernel_projection / k_proj)
    for label, M8, K8 in (("codebook [8,256]", 8, 256), ("kernel_proj [8,2048]", 8, 2048)):
        W8 = rng.standard_normal((M8, K8)).astype(np.float32) * 0.05
        W8[0, 32:64] = 0.0
        x8 = rng.standard_normal(K8).astype(np.float32)
        raw_q8 = encode_q8_0(W8)
        assert len(raw_q8) == M8 * (K8 // 32) * 34
        W8_deq = dequant_q8_0(raw_q8, W8.size).reshape(M8, K8)
        y8_ref = W8_deq @ x8
        y8_metal = metal_gemv_q8_0_exact(raw_q8, x8, K8, M8)
        max_diff_q8 = float(np.max(np.abs(y8_ref - y8_metal)))
        w_max_err_q8 = float(np.max(np.abs(W8 - W8_deq)))
        cos_q8 = float(
            np.dot(W8.ravel(), W8_deq.ravel()) / (np.linalg.norm(W8) * np.linalg.norm(W8_deq))
        )
        print(
            f"  Q8_0 ({label}): metal vs dequant max_abs_diff={max_diff_q8:.3e} | "
            f"weight max_err={w_max_err_q8:.4e} | cos_sim={cos_q8:.6f}"
        )
        assert max_diff_q8 < 1e-4, f"Q8_0 format mismatch: {max_diff_q8}"
        assert cos_q8 > 0.9999, f"Q8_0 quality too low: {cos_q8}"

    # Test narrow vocab slicing index preservation
    cb = np.arange(248320 * 4, dtype=np.float32).reshape(248320, 4)
    cb_narrow = slice_narrow_codebook(cb)
    assert cb_narrow.shape == (96064, 4)
    assert np.array_equal(cb_narrow[0], cb[0])
    assert np.array_equal(cb_narrow[95743], cb[95743])
    assert np.array_equal(cb_narrow[95744], cb[248000])
    assert np.array_equal(cb_narrow[95744 + (248077 - 248000)], cb[248077])  # <|MASK|>
    assert np.array_equal(cb_narrow[96063], cb[248319])
    print("  Narrow codebook slicing: [0..95744) U [248000..248320) -> 96,064 rows PASS")

    print("[self-test] PASS: Q4_K, Q8_0 encoders and narrow slicing verified!")


# ---------------------------------------------------------------------------
# GGUF v3 Binary Writer
# ---------------------------------------------------------------------------

def _pack_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_kv(key: str, val_type: int, val: Any) -> bytes:
    out = bytearray(_pack_gguf_str(key))
    out += struct.pack("<I", val_type)
    if val_type == GGUF_TYPE_UINT32:
        out += struct.pack("<I", int(val))
    elif val_type == GGUF_TYPE_INT32:
        out += struct.pack("<i", int(val))
    elif val_type == GGUF_TYPE_FLOAT32:
        out += struct.pack("<f", float(val))
    elif val_type == GGUF_TYPE_BOOL:
        out += struct.pack("<B", 1 if val else 0)
    elif val_type == GGUF_TYPE_STRING:
        out += _pack_gguf_str(str(val))
    elif val_type == GGUF_TYPE_ARRAY:
        elem_type, items = val
        out += struct.pack("<IQ", elem_type, len(items))
        for it in items:
            if elem_type == GGUF_TYPE_UINT32:
                out += struct.pack("<I", int(it))
            elif elem_type == GGUF_TYPE_INT32:
                out += struct.pack("<i", int(it))
            elif elem_type == GGUF_TYPE_FLOAT32:
                out += struct.pack("<f", float(it))
            elif elem_type == GGUF_TYPE_STRING:
                out += _pack_gguf_str(str(it))
            else:
                raise ValueError(f"Unsupported array elem type: {elem_type}")
    else:
        raise ValueError(f"Unsupported GGUF KV type: {val_type}")
    return bytes(out)


def build_metadata_kvs(
    cfg: Dict[str, Any],
    quant: str,
    narrow_vocab: bool,
    narrow_base_vocab: int,
    narrow_spec_start: int,
    narrow_spec_count: int,
) -> List[Tuple[str, int, Any]]:
    dfl = cfg.get("dflash_config", {})
    arch = "qwen4_dflash2"
    ftype = 15 if quant == "q4_k" else (7 if quant == "q8_0" else 0)
    full_vocab = int(cfg.get("vocab_size", 248320))
    cb_vocab = (narrow_base_vocab + narrow_spec_count) if narrow_vocab else full_vocab

    kvs: List[Tuple[str, int, Any]] = [
        ("general.architecture", GGUF_TYPE_STRING, arch),
        ("general.name", GGUF_TYPE_STRING, "Qwen4-35B-A3B-DFlash2"),
        ("general.file_type", GGUF_TYPE_UINT32, ftype),
        ("general.quantization_version", GGUF_TYPE_UINT32, 2),
        ("general.alignment", GGUF_TYPE_UINT32, GGUF_DEFAULT_ALIGNMENT),
        (f"{arch}.block_count", GGUF_TYPE_UINT32, int(cfg.get("num_hidden_layers", 5))),
        (f"{arch}.embedding_length", GGUF_TYPE_UINT32, int(cfg.get("hidden_size", 2048))),
        (f"{arch}.feed_forward_length", GGUF_TYPE_UINT32, int(cfg.get("intermediate_size", 6144))),
        (f"{arch}.context_length", GGUF_TYPE_UINT32, int(cfg.get("max_position_embeddings", 1048576))),
        (f"{arch}.vocab_size", GGUF_TYPE_UINT32, full_vocab),
        (f"{arch}.attention.head_count", GGUF_TYPE_UINT32, int(cfg.get("num_attention_heads", 16))),
        (f"{arch}.attention.head_count_kv", GGUF_TYPE_UINT32, int(cfg.get("num_key_value_heads", 2))),
        (f"{arch}.attention.key_length", GGUF_TYPE_UINT32, int(cfg.get("head_dim", 128))),
        (f"{arch}.attention.sliding_window", GGUF_TYPE_UINT32, int(cfg.get("sliding_window", 2048))),
        (f"{arch}.attention.is_causal", GGUF_TYPE_BOOL, bool(cfg.get("is_causal", True))),
        (f"{arch}.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, float(cfg.get("rms_norm_eps", 1e-6))),
        (f"{arch}.rope.dimension_count", GGUF_TYPE_UINT32, int(cfg.get("head_dim", 128))),
        (f"{arch}.rope.freq_base", GGUF_TYPE_FLOAT32, float(cfg.get("rope_theta", 1e7))),
        (f"{arch}.rope.is_neox_style", GGUF_TYPE_BOOL, bool(cfg.get("rope_is_neox_style", True))),
        ("dflash2.block_size", GGUF_TYPE_UINT32, int(dfl.get("block_size", 8))),
        ("dflash2.mask_token_id", GGUF_TYPE_UINT32, int(dfl.get("mask_token_id", 248077))),
        ("dflash2.target_layer_ids", GGUF_TYPE_ARRAY, (GGUF_TYPE_UINT32, dfl.get("target_layer_ids", [19, 23, 27, 31, 35]))),
        ("dflash2.conv_kernel_size", GGUF_TYPE_UINT32, int(dfl.get("conv_kernel_size", 2))),
        ("dflash2.conv_group_size", GGUF_TYPE_UINT32, int(dfl.get("conv_group_size", 16))),
        ("dflash2.selector_rank", GGUF_TYPE_UINT32, int(dfl.get("selector_rank", 256))),
        ("dflash2.selector_top_k", GGUF_TYPE_UINT32, int(dfl.get("selector_top_k", 16))),
        ("dflash2.output_multiplier", GGUF_TYPE_FLOAT32, float(dfl.get("output_multiplier", 1.0))),
        ("dflash2.codebook_vocab_size", GGUF_TYPE_UINT32, cb_vocab),
        ("dflash2.narrow_base_vocab", GGUF_TYPE_UINT32, narrow_base_vocab if narrow_vocab else full_vocab),
        ("dflash2.narrow_spec_start", GGUF_TYPE_UINT32, narrow_spec_start if narrow_vocab else full_vocab),
        ("dflash2.narrow_spec_count", GGUF_TYPE_UINT32, narrow_spec_count if narrow_vocab else 0),
    ]
    return kvs


def align_up(v: int, align: int = GGUF_DEFAULT_ALIGNMENT) -> int:
    return ((v + align - 1) // align) * align


def ggml_payload_size(n_elems: int, ggml_type: int) -> int:
    if ggml_type in (GGML_TYPE_F32, GGML_TYPE_I32):
        return n_elems * 4
    if ggml_type == GGML_TYPE_Q8_0:
        assert n_elems % 32 == 0
        return (n_elems // 32) * 34
    if ggml_type == GGML_TYPE_Q4_K:
        assert n_elems % 256 == 0
        return (n_elems // 256) * 144
    raise ValueError(f"Unsupported ggml_type: {ggml_type}")


def compute_accuracy(ref: np.ndarray, approx: np.ndarray) -> Tuple[float, float, float]:
    r = ref.astype(np.float64).ravel()
    a = approx.astype(np.float64).ravel()
    diff = np.abs(r - a)
    max_err = float(np.max(diff)) if diff.size > 0 else 0.0
    diff_norm = float(np.linalg.norm(r - a))
    ref_norm = float(np.linalg.norm(r))
    approx_norm = float(np.linalg.norm(a))
    rel_l2 = diff_norm / ref_norm if ref_norm > 0.0 else 0.0
    cos_sim = (
        float(np.dot(r, a) / (ref_norm * approx_norm))
        if (ref_norm > 0.0 and approx_norm > 0.0)
        else 1.0
    )
    return cos_sim, rel_l2, max_err


def convert(
    input_dir: Path,
    output_path: Path,
    quant: str = "q4_k",
    kv_q8: bool = True,
    narrow_vocab: bool = True,
    narrow_base_vocab: int = DEFAULT_NARROW_BASE_VOCAB,
    narrow_spec_start: int = DEFAULT_NARROW_SPEC_START,
    narrow_spec_count: int = DEFAULT_NARROW_SPEC_COUNT,
    verify: bool = True,
    report_json: Path | None = None,
) -> None:
    t0 = time.perf_counter()
    cfg_path = input_dir / "config.json"
    st_path = input_dir / "model.safetensors"
    if not cfg_path.is_file() or not st_path.is_file():
        raise FileNotFoundError(
            f"Expected config.json and model.safetensors inside {input_dir}"
        )

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    data_base, header = read_safetensors_header(st_path)
    tensor_names = sorted(header.keys())

    # Plan tensor types & aligned offsets
    plan: List[Dict[str, Any]] = []
    cur_off = 0
    for name in tensor_names:
        entry = header[name]
        src_shape = tuple(int(d) for d in entry["shape"])
        is_codebook = name in _CODEBOOK_NAMES
        if is_codebook and narrow_vocab:
            shape = (narrow_base_vocab + narrow_spec_count, src_shape[1])
        else:
            shape = src_shape
        n_elems = 1
        for d in shape:
            n_elems *= d
        gtype = choose_ggml_type(name, entry["dtype"], shape, quant=quant, kv_q8=kv_q8)
        byte_len = ggml_payload_size(n_elems, gtype)
        cur_off = align_up(cur_off, GGUF_DEFAULT_ALIGNMENT)
        # GGUF dims reverse PyTorch/safetensors shape (ne[0] is innermost contiguous dim)
        gguf_dims = list(reversed(shape))
        plan.append(
            dict(
                name=name,
                src_dtype=entry["dtype"],
                src_shape=src_shape,
                shape=shape,
                gguf_dims=gguf_dims,
                n_elems=n_elems,
                ggml_type=gtype,
                offset=cur_off,
                byte_len=byte_len,
                is_codebook=is_codebook,
                entry=entry,
            )
        )
        cur_off += byte_len

    kvs = build_metadata_kvs(
        cfg,
        quant=quant,
        narrow_vocab=narrow_vocab,
        narrow_base_vocab=narrow_base_vocab,
        narrow_spec_start=narrow_spec_start,
        narrow_spec_count=narrow_spec_count,
    )

    # Assemble GGUF v3 header
    hdr_buf = bytearray()
    hdr_buf += struct.pack("<IIQQ", GGUF_MAGIC, GGUF_VERSION, len(plan), len(kvs))
    for k, vt, v in kvs:
        hdr_buf += _pack_kv(k, vt, v)
    for item in plan:
        hdr_buf += _pack_gguf_str(item["name"])
        dims = item["gguf_dims"]
        hdr_buf += struct.pack("<I", len(dims))
        for d in dims:
            hdr_buf += struct.pack("<Q", d)
        hdr_buf += struct.pack("<IQ", item["ggml_type"], item["offset"])

    data_offset = align_up(len(hdr_buf), GGUF_DEFAULT_ALIGNMENT)
    hdr_buf += b"\x00" * (data_offset - len(hdr_buf))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")

    stats: List[Dict[str, Any]] = []
    min_cos_by_type: Dict[str, Tuple[float, str]] = {}
    max_l2_by_type: Dict[str, Tuple[float, str]] = {}
    max_err_by_type: Dict[str, Tuple[float, str]] = {}
    bytes_by_type: Dict[str, int] = {}
    count_by_type: Dict[str, int] = {}

    with st_path.open("rb") as fin, tmp_path.open("wb") as fout:
        fout.write(hdr_buf)
        written_rel = 0

        for idx, item in enumerate(plan):
            if item["offset"] > written_rel:
                fout.write(b"\x00" * (item["offset"] - written_rel))
                written_rel = item["offset"]

            arr = load_safetensor_array(fin, data_base, item["entry"])
            if item["is_codebook"] and narrow_vocab:
                arr = slice_narrow_codebook(
                    arr, narrow_base_vocab, narrow_spec_start, narrow_spec_count
                )
            assert tuple(arr.shape) == item["shape"], (
                f"Shape mismatch on {item['name']}: {arr.shape} != {item['shape']}"
            )

            gtype = item["ggml_type"]
            tname = GGML_TYPE_NAME[gtype]

            if gtype == GGML_TYPE_I32:
                arr_i32 = np.ascontiguousarray(arr, dtype="<i4")
                payload = arr_i32.tobytes()
                cos_sim, rel_l2, max_err = (1.0, 0.0, 0.0)
            elif gtype == GGML_TYPE_F32:
                arr_f32 = np.ascontiguousarray(arr, dtype="<f4")
                payload = arr_f32.tobytes()
                cos_sim, rel_l2, max_err = (1.0, 0.0, 0.0)
            elif gtype == GGML_TYPE_Q8_0:
                payload = encode_q8_0(arr)
                if verify:
                    deq = dequant_q8_0(payload, item["n_elems"])
                    cos_sim, rel_l2, max_err = compute_accuracy(arr, deq)
                    if cos_sim <= 0.9999:
                        raise AssertionError(
                            f"Q8_0 accuracy check failed on {item['name']}: cos_sim={cos_sim:.6f}"
                        )
                else:
                    cos_sim, rel_l2, max_err = (1.0, 0.0, 0.0)
            elif gtype == GGML_TYPE_Q4_K:
                payload = encode_q4_k(arr)
                if verify:
                    deq = dequant_q4_k(payload, item["n_elems"])
                    cos_sim, rel_l2, max_err = compute_accuracy(arr, deq)
                    if cos_sim <= 0.995:
                        raise AssertionError(
                            f"Q4_K accuracy check failed on {item['name']}: cos_sim={cos_sim:.6f}"
                        )
                else:
                    cos_sim, rel_l2, max_err = (1.0, 0.0, 0.0)
            else:
                raise ValueError(f"Unexpected ggml_type {gtype}")

            assert len(payload) == item["byte_len"], (
                f"Payload length mismatch on {item['name']}: {len(payload)} != {item['byte_len']}"
            )
            fout.write(payload)
            written_rel += len(payload)

            bytes_by_type[tname] = bytes_by_type.get(tname, 0) + len(payload)
            count_by_type[tname] = count_by_type.get(tname, 0) + 1
            if tname not in min_cos_by_type or cos_sim < min_cos_by_type[tname][0]:
                min_cos_by_type[tname] = (cos_sim, item["name"])
            if tname not in max_l2_by_type or rel_l2 > max_l2_by_type[tname][0]:
                max_l2_by_type[tname] = (rel_l2, item["name"])
            if tname not in max_err_by_type or max_err > max_err_by_type[tname][0]:
                max_err_by_type[tname] = (max_err, item["name"])

            stats.append(
                dict(
                    index=idx,
                    name=item["name"],
                    src_dtype=item["src_dtype"],
                    src_shape=list(item["src_shape"]),
                    shape=list(item["shape"]),
                    gguf_dims=item["gguf_dims"],
                    ggml_type=tname,
                    offset=item["offset"],
                    bytes=len(payload),
                    cos_sim=cos_sim,
                    rel_l2=rel_l2,
                    max_abs_err=max_err,
                )
            )

    os.replace(tmp_path, output_path)
    elapsed = time.perf_counter() - t0
    final_size = output_path.stat().st_size

    print(
        f"[convert_dflash2] Wrote {output_path} ({final_size / 1048576:.2f} MiB, "
        f"{len(plan)} tensors, data_offset={data_offset}) in {elapsed:.2f}s"
    )
    for tname in ("Q4_K", "Q8_0", "F32", "I32"):
        if tname in count_by_type:
            mc, mc_n = min_cos_by_type[tname]
            ml, ml_n = max_l2_by_type[tname]
            me, me_n = max_err_by_type[tname]
            print(
                f"  {tname:4s}: {count_by_type[tname]:3d} tensors | "
                f"{bytes_by_type[tname] / 1048576:7.2f} MiB | "
                f"min cos_sim={mc:.6f} ({mc_n}) | "
                f"max rel_l2={ml:.6f} ({ml_n}) | "
                f"max abs_err={me:.4e} ({me_n})"
            )

    if report_json is not None:
        report_json.parent.mkdir(parents=True, exist_ok=True)
        report = dict(
            output_path=str(output_path),
            file_size_bytes=final_size,
            data_offset=data_offset,
            tensor_count=len(plan),
            kv_count=len(kvs),
            elapsed_s=elapsed,
            quant=quant,
            kv_q8=kv_q8,
            narrow_vocab=narrow_vocab,
            narrow_base_vocab=narrow_base_vocab,
            narrow_spec_start=narrow_spec_start,
            narrow_spec_count=narrow_spec_count,
            summary_by_type={
                t: dict(
                    count=count_by_type[t],
                    bytes=bytes_by_type[t],
                    min_cos_sim=min_cos_by_type[t][0],
                    min_cos_tensor=min_cos_by_type[t][1],
                    max_rel_l2=max_l2_by_type[t][0],
                    max_rel_l2_tensor=max_l2_by_type[t][1],
                    max_abs_err=max_err_by_type[t][0],
                    max_abs_err_tensor=max_err_by_type[t][1],
                )
                for t in ("Q4_K", "Q8_0", "F32", "I32")
                if t in count_by_type
            },
            tensors=stats,
        )
        report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Convert incoai/Qwen4-35B-A3B-DFlash2 safetensors to Malm GGUF v3."
    )
    ap.add_argument(
        "input_dir",
        nargs="?",
        default="/Users/helge/code/malm/models/Qwen4-35B-A3B-DFlash2",
        help="Directory containing config.json and model.safetensors",
    )
    ap.add_argument(
        "-o",
        "--output",
        default=None,
        help="Output GGUF file path (default: <input_dir>/dflash2-<quant>.gguf)",
    )
    ap.add_argument(
        "--quant",
        choices=("q4_k", "q8_0", "f32"),
        default="q4_k",
        help="Primary quantization for large linear projections (default: q4_k)",
    )
    ap.add_argument(
        "--kv-q4k",
        action="store_true",
        help="Quantize small k_proj/v_proj [256, 2048] to Q4_K instead of Q8_0",
    )
    ap.add_argument(
        "--full-vocab",
        action="store_true",
        help="Keep full 248,320 codebook rows instead of narrow 96,064 slice",
    )
    ap.add_argument(
        "--no-verify",
        action="store_true",
        help="Skip per-tensor dequantization accuracy verification",
    )
    ap.add_argument(
        "--self-test",
        action="store_true",
        help="Run unit tests checking Q4_K/Q8_0 encoders and narrow slicing",
    )
    ap.add_argument(
        "--report-json",
        default=None,
        help="Optional path to write full per-tensor conversion & accuracy report JSON",
    )
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return

    in_dir = Path(args.input_dir)
    out_path = (
        Path(args.output)
        if args.output
        else in_dir / f"dflash2-{args.quant}.gguf"
    )
    rep_path = Path(args.report_json) if args.report_json else None
    convert(
        in_dir,
        out_path,
        quant=args.quant,
        kv_q8=not args.kv_q4k,
        narrow_vocab=not args.full_vocab,
        verify=not args.no_verify,
        report_json=rep_path,
    )


if __name__ == "__main__":
    main()
