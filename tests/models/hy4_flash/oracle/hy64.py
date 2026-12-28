"""Independent NumPy implementation of the Hy4.1 Flash text layer maths (no torch, no reference code).

Written from the formulas, in the shape an engine would use:
  * attention stays in latent space: q~_h = [Wk_h^T q_nope_h ; rot(q_rope_h)] scores the 576-wide cached entry
    directly and the 512-wide value latent is averaged BEFORE Wv_h; K and V are never expanded;
  * the indexer keeps completed pooled groups plus a small ring of raw token keys, and truncate(n) is
    enough to roll back drafts. No pooled entry for an incomplete group ever exists.
`Num` selects the arithmetic: exact (FP64), FP32, or rounding at the boundaries a fast kernel would have.
"""
import numpy as np
import ml_dtypes as md

W, BUDGET_GROUPS, R = 512, 512, 4   # window incl. current token; groups incl. the query's own; tokens per group
MAG, HC_EPS, RMS_EPS, ROUTE_SCALE, TOPK, CLAMP = 2.0, 1e-6, 1e-5, 3.998, 16, 10.0
F32EPS = float(np.finfo(np.float32).eps)  # torch.nn.RMSNorm default eps for BF16/FP32 inputs

bf16 = lambda x: x.astype(np.float32).astype(md.bfloat16).astype(x.dtype)
def fp8_dyn(x, axis=-1):
    """max-scaled E4M3 round trip per vector."""
    s = np.maximum(np.abs(x).max(axis, keepdims=True), 1e-12) / 448.0
    return np.clip(x / s, -448, 448).astype(md.float8_e4m3fn).astype(x.dtype) * s   # one rounding, directly from the working type
class Num:
    """dt: working type. act: rounding of activations at op boundaries. kv: rounding of the latent cache.
    pool: rounding inside the 4-token pooling. idx: rounding of index keys and queries."""
    def __init__(s, dt=np.float64, act=None, kv=None, pool=None, idx=None):
        n = lambda x: x
        s.dt, s.act, s.kv, s.pool, s.idx = dt, act or n, kv or n, pool or n, idx or n

def rms(x, w, eps=RMS_EPS): return x * (1.0 / np.sqrt(np.mean(x * x, -1, keepdims=True) + x.dtype.type(eps))) * w
def sig(x): return np.where(x >= 0, 1 / (1 + np.exp(-np.abs(x))), np.exp(-np.abs(x)) / (1 + np.exp(-np.abs(x)))).astype(x.dtype)
def silu(x): return x * sig(x)

def inv_freq(theta): # FP32 arithmetic on purpose: the trained model's constants are FP32
    return 1.0 / (np.float32(theta) ** (np.arange(0, 64, 2, dtype=np.float32) / np.float32(64)))
def rot(x, pos, theta, dt):
    """x[T, ..., 64], adjacent pairs (even, odd) rotated by pos * inv_freq."""
    a = pos.astype(dt)[:, None] * inv_freq(theta).astype(dt)
    c, s = np.cos(a), np.sin(a)
    sh = (len(pos),) + (1,) * (x.ndim - 2) + (32,)
    c, s = c.reshape(sh), s.reshape(sh)
    o = np.empty_like(x); e, d = x[..., 0::2], x[..., 1::2]
    o[..., 0::2] = e * c - d * s; o[..., 1::2] = e * s + d * c
    return o

class HyperConnection:
    """one shared RMS over all four streams, scalar weight per stream (not per feature)."""
    def __init__(s, w, p, num): s.fn, s.b, s.s, s.n = (w[p + ".hc_fn"].astype(num.dt), w[p + ".hc_base"].astype(num.dt), w[p + ".hc_scale"].astype(num.dt), num)
    def pre(s, h):
        f = h.reshape(len(h), -1); r = 1 / np.sqrt(np.mean(f * f, -1, keepdims=True) + f.dtype.type(RMS_EPS))
        m = (f @ s.fn.T) * r
        a = sig(m[:, :4] * s.s[0] + s.b[:4]) + f.dtype.type(HC_EPS)
        g = f.dtype.type(MAG) * sig(m[:, 4:] * s.s[1] + s.b[4:]) + f.dtype.type(HC_EPS)
        return s.n.act(np.einsum("ts,tsd->td", a, h)), g
    @staticmethod
    def post(h, g, y): return g[:, :, None] * y[:, None, :] + h

class Indexer:
    def __init__(s, w, p, num, theta, draft=8):
        g = lambda k: w[p + "." + k].astype(num.dt)
        s.n, s.theta = num, theta
        s.wq, s.wh, s.wk, s.kn = g("query_projection.weight"), g("head_weight_projection.weight"), g("token_key_projection.weight"), g("token_key_norm.weight")
        s.pv, s.pg, s.pn, s.ape = g("key_value_projection.weight"), g("key_gate_projection.weight"), g("key_norm.weight"), g("intra_group_ape")
        s.ring_n = R * int(2 ** np.ceil(np.log2(np.ceil((R + draft) / R))))
        s.ring = np.zeros((s.ring_n, 128), num.dt); s.groups = np.zeros((0, 128), num.dt); s.len = 0
    def pool(s, raw, g):  # raw[G,4,128], g[G] group ids
        q = s.n.pool; raw = raw.astype(s.n.dt)
        v = q(raw @ s.pv.T); a = q(q(raw @ s.pg.T) + s.ape); a = np.exp(a - a.max(1, keepdims=True))
        k = q(rms(q((v * (a / a.sum(1, keepdims=True))).sum(1)), s.pn))
        return s.n.idx(np.concatenate([k[:, :64], s.n.act(rot(k[:, 64:], g * R, s.theta, s.n.dt))], -1))
    def step(s, x, qa, want_scores=False):
        """returns list of selected PRIOR group ids per query (ascending); own group is implicit."""
        T, t0 = len(x), s.len; pos = np.arange(t0, t0 + T)
        tk = s.n.act(rms(s.n.act(x @ s.wk.T), s.kn))
        g0, g1 = t0 // R, (t0 + T) // R
        if g1 > g0:                                    # gather: old members from the ring, new from tk
            m = np.arange(g0 * R, g1 * R); raw = np.where((m < t0)[:, None], s.ring[m % s.ring_n], tk[np.maximum(m - t0, 0)])
            s.groups = np.concatenate([s.groups[:g0], s.pool(raw.reshape(-1, R, 128), np.arange(g0, g1))])
        keep = pos[-s.ring_n:]; s.ring[keep % s.ring_n] = tk[keep - t0]; s.len = t0 + T   # retain AFTER reading
        q = s.n.act(qa @ s.wq.T).reshape(T, 16, 128)
        q = s.n.idx(np.concatenate([q[..., :64], s.n.act(rot(q[..., 64:], pos, s.theta, s.n.dt))], -1))
        hw = s.n.act(x @ s.wh.T) * s.n.dt(16 ** -0.5 * 128 ** -0.5)
        sc = np.zeros((T, len(s.groups)), s.n.dt)
        for h in range(16): sc += hw[:, h, None] * np.maximum(q[:, h] @ s.groups.T, 0)
        sel = []; marg = np.full(T, np.inf)
        for i, t in enumerate(pos):
            own = t // R; r = sc[i, :own]; k = BUDGET_GROUPS - 1
            if own <= k: sel.append(np.arange(own))
            else:
                o = np.argpartition(-r, [k - 1, k]); sel.append(np.sort(o[:k])); marg[i] = (r[o[k - 1]] - r[o[k]]) / max(np.abs(r).max(), 1e-300)
        s.last = dict(token_keys=tk, scores=sc, margin=marg, q=q, hw=hw)
        return sel
    def truncate(s, n):
        assert s.len - n <= s.ring_n - R; s.len = n; s.groups = s.groups[: n // R]

class Attention:
    def __init__(s, w, p, num, sparse, draft=8):
        g = lambda k: w[p + "." + k].astype(num.dt)
        s.n, s.sparse, s.H = num, sparse, 32 if sparse else 64
        s.theta = 1e7 if sparse else 1e4
        s.qa, s.qan, s.qb = g("q_a_proj.weight"), g("q_a_layernorm.weight"), g("q_b_proj.weight")
        s.ka, s.kan = g("kv_a_proj_with_mqa.weight"), g("kv_a_layernorm.weight")
        kv = g("kv_b_proj.weight").reshape(s.H, 448, 512); s.Wk, s.Wv = kv[:, :192], kv[:, 192:]
        s.gate, s.o, s.sink = g("linear_gate.weight"), g("o_proj.weight"), g("learnable_sink_param")
        s.ix = Indexer(w, p + ".compressed_indexer", num, s.theta, draft) if sparse else None
        s.lat = np.zeros((0, 576), num.dt); s.len = 0
    def step(s, x, tap=None):
        a, T, t0 = s.n.act, len(x), s.len; pos = np.arange(t0, t0 + T)
        qa = a(rms(a(x @ s.qa.T), s.qan)); q = a(qa @ s.qb.T).reshape(T, s.H, 256)
        qr = a(rot(q[..., 192:], pos, s.theta, s.n.dt))
        c = a(x @ s.ka.T); new = np.concatenate([a(rms(c[:, :512], s.kan)), a(rot(c[:, 512:], pos, s.theta, s.n.dt))], -1)
        s.lat = np.concatenate([s.lat[:t0], np.concatenate([s.n.kv(new[:, :512]), s.n.kv(new[:, 512:])], -1)]); s.len = t0 + T
        S = s.len; allow = np.zeros((T, S), bool)
        if s.sparse:
            sel = s.ix.step(x, qa)
            for i, t in enumerate(pos):
                allow[i, (sel[i][:, None] * R + np.arange(R)).ravel()] = True; allow[i, t // R * R: t + 1] = True
        else:
            for i, t in enumerate(pos): allow[i, max(0, t - W + 1): t + 1] = True
            sel = None
        lo = 0 if s.sparse else max(0, t0 - W + 1); lat, al = s.lat[lo:], allow[:, lo:]
        out = np.empty((T, s.H, 256), s.n.dt); mass = np.empty((T, s.H), s.n.dt)
        for h in range(s.H):
            z = np.concatenate([q[:, h, :192] @ s.Wk[h], qr[:, h]], -1) @ lat.T * s.n.dt(1 / 16)
            z[~al] = -np.inf; m = np.maximum(z.max(-1), s.sink[h])[:, None]
            e = np.exp(z - m); den = e.sum(-1) + np.exp(s.sink[h] - m[:, 0]); mass[:, h] = np.exp(s.sink[h] - m[:, 0]) / den
            out[:, h] = ((e / den[:, None]) @ lat[:, :512]) @ s.Wv[h].T
        out = a(out); y = a(a(out.reshape(T, -1) * sig(a(x @ s.gate.T))) @ s.o.T)
        if tap is not None: tap.update(q_a=qa, latent=new, attn=out, sink_mass=mass, attn_out=y, sel=sel)
        return y, sel
    def truncate(s, n):
        s.len = n; s.lat = s.lat[:n]
        if s.ix: s.ix.truncate(n)

class AttnHalf:
    """streams -> iHC pre -> norm -> attention -> sandwich norm -> iHC post"""
    def __init__(s, w, L, num=None, draft=8):
        num = num or Num(); p = f"model.layers.{L}"; s.n = num
        s.hc = HyperConnection(w, p + ".hc_attn_layer.hc_pre", num); s.ni = w[p + ".input_layernorm.weight"].astype(num.dt)
        s.no = w[p + ".self_attn.post_proj_norm.weight"].astype(num.dt)
        s.att = Attention(w, p + ".self_attn", num, L < 2 or (L - 1) % 4 == 0, draft)
    def step(s, h, tap=None):
        h = h.astype(s.n.dt); x, g = s.hc.pre(h); xn = s.n.act(rms(x, s.ni)); y, sel = s.att.step(xn, tap)
        yn = s.n.act(rms(y, s.no)); r = s.n.act(s.hc.post(h, g, yn))
        if tap is not None: tap.update(pre=x, post_gain=g, x=xn, attn_norm=yn, streams=r)
        return r, sel
    def truncate(s, n): s.att.truncate(n)

def mlp(x, w, p): return (silu(x @ w[p + ".gate_proj.weight"].astype(x.dtype).T) * (x @ w[p + ".up_proj.weight"].astype(x.dtype).T)) @ w[p + ".down_proj.weight"].astype(x.dtype).T

def router(x, gate, bias):
    """x is the FULL-width normalized input. choice uses sigmoid + bias; weights use sigmoid without bias."""
    p = sig(x @ gate.astype(x.dtype).T); c = p + bias.astype(x.dtype)
    i = np.argsort(-c, -1, kind="stable")[:, :TOPK]; v = np.take_along_axis(p, i, -1)
    s = np.sort(-c, -1); return i, v / (v.sum(-1, keepdims=True) + 1e-20) * ROUTE_SCALE, s[:, TOPK] - s[:, TOPK - 1]

def nvfp4(w, s, s2):
    """two 4-bit E2M1 values per byte, low nibble first; block scale per 16 columns, one global scale."""
    v = np.array([0, .5, 1, 1.5, 2, 3, 4, 6]); v = np.concatenate([v, -v])
    x = np.stack([v[w & 15], v[w >> 4]], -1).reshape(len(w), -1)
    return x * np.repeat(s.astype(np.float64), 16, 1) * float(s2)

def moe(x, w, L, experts, stats=None):
    """latent MoE: down-project, 16 clamped SwiGLU experts, up-project, add full-width shared expert, sandwich norm."""
    p = f"model.layers.{L}.mlp"; i, v, m = router(x, w[p + ".gate.weight"], w[p + ".gate.e_score_correction_bias"])
    z = x @ w[p + ".routed_expert_down_proj.weight"].astype(x.dtype).T; r = np.zeros_like(z); nclamp = 0
    for t in range(len(x)):
        for e, c in zip(i[t], v[t]):
            G, U, D = experts[int(e)]; g, u = z[t] @ G.T, z[t] @ U.T
            nclamp += int((g > CLAMP).sum() + (np.abs(u) > CLAMP).sum())
            r[t] += c * ((silu(np.minimum(g, CLAMP)) * np.clip(u, -CLAMP, CLAMP)) @ D.T)
    y = r @ w[p + ".routed_expert_up_proj.weight"].astype(x.dtype).T + mlp(x, w, p + ".shared_experts")
    out = rms(y, w[p + ".combine_output_norm.weight"].astype(x.dtype))
    if stats is not None: stats.update(idx=i, weight=v, margin=m, clamped=nclamp, routed=r)
    return out

class EngramHash:
    """n-gram ids -> 16 global rows. Pure Python integers with explicit signed 64-bit wrap."""
    def __init__(s, layer1, table, primes, pad=120002, seed=0):
        s.map, s.pad = table, pad; s.primes = [int(q) for o in primes for q in o]
        half = max(1, (2 ** 63 - 1) // (int(table.max()) + 1) // 2)
        s.mul = [int(m) * 2 + 1 for m in np.random.default_rng(seed + 10007 * layer1).integers(0, half, size=3, dtype=np.int64)]
        s.off = np.concatenate([[0], np.cumsum(s.primes)[:-1]])
    def rows(s, ids, history=()):
        """history = up to two ids before ids[0]; anything missing is the pad id."""
        a = [s.pad, s.pad] + list(history); a = a[-2:] + [int(i) for i in ids]
        c = [int(s.map[i]) if i < len(s.map) else int(s.map[s.pad]) for i in a]; out = []
        wrap = lambda v: (v + 2 ** 63) % 2 ** 64 - 2 ** 63
        for t in range(2, len(a)):
            b = wrap(c[t] * s.mul[0]) ^ wrap(c[t - 1] * s.mul[1]); u = b ^ wrap(c[t - 2] * s.mul[2])
            out.append([(b if j < 8 else u) % s.primes[j] + int(s.off[j]) for j in range(16)])
        return np.array(out, np.int64)

def engram(h, emb, w, L, fp8=True, tap=None):
    """h[T,4,3072] streams, emb[T,16,96] table rows -> residual for each stream."""
    p = f"model.layers.{L}.engram_layer"; g = lambda k: w[f"{p}.{k}"].astype(h.dtype)
    e = emb.astype(h.dtype); e = fp8_dyn(e) if fp8 else e
    e = np.stack([rms(e[:, j], g(f"lookup_per_head_norms.{j}.weight"), F32EPS) for j in range(16)], 1).reshape(len(h), -1)
    v = e @ g("value_proj.weight").T + g("value_proj.bias"); sigl = g("unified_pre_gamma") * rms(v, 1.0, F32EPS)
    out, gates = np.empty_like(h), []
    for c in range(4):
        k = rms(e @ g(f"key_projs.{c}.weight").T + g(f"key_projs.{c}.bias"), g(f"norm_key.{c}.weight"), F32EPS)
        q = rms(h[:, c], g(f"norm_query.{c}.weight"), F32EPS); d = (k * q).sum(-1) / np.sqrt(3072)
        gate = sig(np.sign(d) * np.sqrt(np.maximum(np.abs(d), 1e-6))); gates.append(gate)
        out[:, c] = (gate[:, None] + g(f"unified_per_hc_scales.{c}")) * sigl
    if tap is not None: tap.update(gates=np.stack(gates, 1), signal=sigl, embeddings=e)
    return out
