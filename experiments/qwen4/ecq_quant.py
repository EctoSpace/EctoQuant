"""EctoQuant affine quantizer that writes MLX's packed layout (so MLX's quantized kernels read it unchanged).

Per group of `group` weights: try range shrink factors `alphas` around the min-max range, keep the (scale, bias)
with the smallest squared error after BF16 rounding of scale and bias. Codes are packed 32 / bits per uint32, lowest
bits first, exactly as mx.quantize does (checked against mx.dequantize in self_test)."""

import mlx.core as mx

ALPHAS = (1.0, 0.97, 0.94, 0.91, 0.88, 0.85, 0.82)


def quantize(w: mx.array, group: int = 64, bits: int = 4, alphas=ALPHAS):
    shp = w.shape
    maxq = 2 ** bits - 1
    g = w.astype(mx.float32).reshape(-1, group)
    lo0, hi0 = g.min(-1, keepdims=True), g.max(-1, keepdims=True)
    mid = (lo0 + hi0) / 2
    best = None
    for a in alphas:
        lo, hi = mid + (lo0 - mid) * a, mid + (hi0 - mid) * a
        s = mx.maximum((hi - lo) / maxq, 1e-8).astype(mx.bfloat16).astype(mx.float32)
        b = lo.astype(mx.bfloat16).astype(mx.float32)
        q = mx.clip(mx.round((g - b) / s), 0, maxq)
        e = ((q * s + b - g) ** 2).sum(-1, keepdims=True)
        if best is None:
            best = [e, q, s, b]
        else:
            m = e < best[0]
            best = [mx.where(m, e, best[0]), mx.where(m, q, best[1]), mx.where(m, s, best[2]), mx.where(m, b, best[3])]
    _, q, s, b = best
    per = 32 // bits
    q = q.astype(mx.uint32).reshape(-1, per)
    shifts = mx.arange(per, dtype=mx.uint32) * bits
    packed = (q << shifts).sum(-1).astype(mx.uint32)
    lead = shp[:-1]
    return (packed.reshape(*lead, shp[-1] // per), s.astype(mx.bfloat16).reshape(*lead, shp[-1] // group),
            b.astype(mx.bfloat16).reshape(*lead, shp[-1] // group))


def self_test():
    mx.random.seed(0)
    w = (mx.random.normal((64, 512)) * 0.02).astype(mx.bfloat16)
    q, s, b = quantize(w, 64, 4, alphas=(1.0,))
    dq = mx.dequantize(q, s, b, group_size=64, bits=4)
    g = w.astype(mx.float32).reshape(-1, 64)
    lo = g.min(-1, keepdims=True).astype(mx.bfloat16).astype(mx.float32)
    sc = ((g.max(-1, keepdims=True) - g.min(-1, keepdims=True)) / 15).astype(mx.bfloat16).astype(mx.float32)
    mine = (mx.clip(mx.round((g - lo) / sc), 0, 15) * sc + lo).reshape(w.shape)
    d = float(mx.abs(dq.astype(mx.float32) - mine).max())
    q2, s2, b2 = quantize(w, 64, 4)
    wf = w.astype(mx.float32)
    e = lambda x: float(((x.astype(mx.float32) - wf) ** 2).mean())
    q0, s0, b0 = mx.quantize(w, group_size=64, bits=4)
    return {"layout_max_diff": d, "mse_mx_quantize": e(mx.dequantize(q0, s0, b0, group_size=64, bits=4)),
            "mse_minmax": e(dq), "mse_clip_search": e(mx.dequantize(q2, s2, b2, group_size=64, bits=4))}


if __name__ == "__main__":
    print(self_test())
