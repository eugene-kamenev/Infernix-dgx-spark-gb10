"""Golden fixtures of Hy4.1 Flash's ops from real weights and real text: iHC, router, experts, Engram, group index and latent attention.

    python3 generate_golden.py DIR [--text FILE ...]

fetches the few tensors it needs into DIR/weights (range reads of a pinned revision) and writes DIR/*.safetensors.
Point INFERNIX_HY4_FIXTURES at DIR to run the *_golden and *_fixture tests. Needs numpy, ml_dtypes and tokenizers, and about 2
minutes. Files already in DIR are kept. The weights are under the Tencent Hy License, Version 1.0: do not pass the files on.

Every stage's inputs are BF16-representable and given, so a kernel is judged on its own error only. Expected values are FP64
(hy64.py). Tolerances (tol_*) come from the arithmetic, not from a kernel's results; u = 2^-24:
  An FP32 dot product of n terms rounds each product and each partial sum once, independently, by <= u relative. With partial
  sums behaving like a random walk plus the drift to the total, the error has rms <= u sqrt(n P (1/n + 1/2) + n S^2 / 3), where
  P = sum (a_i b_i)^2 and S is the exact sum, in natural order; blocked and tree sums do better. dt() is 6 times that.
  Errors that pass through a second product are independent across terms and combine as a root sum of squares (prop()).
  Everything after the products is propagated to first order.
They assume FP32 results; for a BF16 result add half a BF16 step at |expected| + tol. `topk_index` and `selected_prior_groups`
are compared as sets: an entry may differ only where `ambiguous` is 1, that is where rounding could move it across the cut."""
import argparse
import concurrent.futures as futures
import json
import os
from pathlib import Path
import urllib.request

import ml_dtypes as md
import numpy as np

import hy64

REPO, REVISION = "RadixArk/Hy4.1-flash-NVFP4", "1e84bce5843fd80cb48d9bc0c8cfe9bc1b543be9"
TOKENS, ROW_TOKENS = 4400, 48  # of the text; of them with real Engram rows
f64, U = np.float64, 2.0 ** -24
READ = {"F32": np.float32, "I32": np.int32, "I64": np.int64, "U8": np.uint8, "BF16": md.bfloat16, "F8_E4M3": md.float8_e4m3fn,
        "F64": np.float64, "BOOL": np.bool_}
WRITE = {np.dtype("float32"): "F32", np.dtype("float64"): "F64", np.dtype("int32"): "I32", np.dtype("int64"): "I64", np.dtype("uint8"): "U8"}


# ---- files

def load(path):
    """A safetensors file as NumPy arrays; BF16 and E4M3 widened to FP32, both exact."""
    m = np.memmap(path, np.uint8, "r")
    n = int.from_bytes(m[:8].tobytes(), "little")
    out = {}
    for k, v in json.loads(m[8:8 + n].tobytes()).items():
        if k == "__metadata__": continue
        a, b = v["data_offsets"]
        x = np.frombuffer(m[8 + n + a:8 + n + b].tobytes(), READ[v["dtype"]]).reshape(v["shape"])
        out[k] = x.astype(np.float32) if v["dtype"] in ("BF16", "F8_E4M3") else x
    return out


def write(path, items):
    """items: name -> (dtype, shape, bytes)"""
    header, offset = {}, 0
    for k, (dtype, shape, data) in items.items():
        header[k] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + len(data)]}
        offset += len(data)
    h = json.dumps(header).encode()
    h += b" " * (-len(h) % 8)
    part = Path(f"{path}.part")
    with open(part, "wb") as f:
        f.write(len(h).to_bytes(8, "little") + h)
        for _, _, data in items.values(): f.write(data)
    os.replace(part, path)


class Checkpoint:
    """Range reads of the pinned revision."""

    def __init__(self, root):
        self.root, self.index, self.headers = root, None, {}

    def get(self, file, begin=None, size=None):
        request = urllib.request.Request(f"https://huggingface.co/{REPO}/resolve/{REVISION}/{file}")
        if begin is not None: request.add_header("Range", f"bytes={begin}-{begin + size - 1}")
        with urllib.request.urlopen(request, timeout=120) as response: data = response.read()
        if begin is not None and len(data) != size: raise OSError(f"{file}: {len(data)} of {size} bytes")
        return data

    def text(self, file):
        path = self.root / file
        if not path.exists(): path.write_bytes(self.get(file))
        return path.read_text(encoding="utf-8")

    def names(self):
        if self.index is None: self.index = json.loads(self.text("model.safetensors.index.json"))["weight_map"]
        return self.index

    def where(self, name):
        file = self.names()[name]
        if file not in self.headers:
            n = int.from_bytes(self.get(file, 0, 8), "little")
            self.headers[file] = 8 + n, json.loads(self.get(file, 8, n))
        base, header = self.headers[file]
        v = header[name]
        return file, base + v["data_offsets"][0], v["data_offsets"][1] - v["data_offsets"][0], v["dtype"], v["shape"]

    def tensors(self, out, names):
        path = self.root / f"{out}.safetensors"
        if not path.exists():
            def one(name):
                file, begin, size, dtype, shape = self.where(name)
                return name, (dtype, shape, self.get(file, begin, size))
            with futures.ThreadPoolExecutor(4) as pool: write(path, dict(pool.map(one, names() if callable(names) else names)))
        return load(path)

    def rows(self, out, name, ids):
        """Rows `ids` of a matrix, one row per id."""
        path, ids = self.root / f"{out}.safetensors", np.asarray(ids)
        if not path.exists():
            file, begin, size, dtype, shape = self.where(name)
            wide, wanted = size // shape[0], np.unique(ids).astype(np.int64)
            runs = np.split(wanted, np.where(np.diff(wanted) > 1)[0] + 1)
            with futures.ThreadPoolExecutor(8) as pool:
                data = b"".join(pool.map(lambda r: self.get(file, begin + int(r[0]) * wide, len(r) * wide), runs))
            write(path, {"rows": (dtype, [len(wanted), shape[1]], data), "index": ("I64", [len(wanted)], wanted.tobytes())})
        held = load(path)
        return held["rows"][np.searchsorted(held["index"], ids)].astype(f64)



b16 = lambda x: hy64.bf16(np.asarray(x, f64))
F32 = lambda x: np.asarray(x, np.float32)


def dt(X, Y):
    """Tolerance of the FP32 product X @ Y.T."""
    n = X.shape[-1]
    return 6 * U * np.sqrt((X * X) @ (Y * Y).T * (1 + n / 2) + n * (X @ Y.T) ** 2 / 3)


def prop(eX, Y):
    """Independent errors eX (already 6-sigma) carried through X @ Y.T."""
    return np.sqrt((eX * eX) @ (Y * Y).T)



# ---- real inputs

def token_ids(checkpoint, out, texts):
    path = out / "token_ids.npy"
    if not path.exists():
        from tokenizers import Tokenizer
        tokenizer = Tokenizer.from_str(checkpoint.text("tokenizer.json"))
        text = "".join(Path(t).read_text(encoding="utf-8") for t in texts)
        ids = [120000] + tokenizer.encode(text, add_special_tokens=False).ids[:TOKENS - 1]
        if len(ids) != TOKENS: raise SystemExit(f"the text has {len(ids)} tokens, {TOKENS} are needed")
        np.save(path, np.array(ids, np.int64))
    return np.load(path)


def layer1_input(w, streams, path):
    """The true input streams of layer 1, whose predecessor needs no expert. It stands in for the input of layers 3 and 5."""
    if not path.exists():
        r, _ = hy64.AttnHalf(w, 0).step(streams)
        p = "model.layers.0"
        hc = hy64.HyperConnection(w, p + ".hc_mlp_layer.hc_pre", hy64.Num())
        x, gain = hc.pre(r)
        y = hy64.mlp(hy64.rms(x, w[p + ".post_attention_layernorm.weight"].astype(f64)), w, p + ".mlp")
        np.save(path, hc.post(r, gain, hy64.rms(y, w[p + ".mlp.post_fc2_norm.weight"].astype(f64))))
    return np.load(path)


# ---- the fixtures

def ihc(s):
    d = {}
    pick = np.r_[0:4, 100, 511, 512, 2047, 4399]
    for tag, p, source in (("l0_attn", "model.layers.0.hc_attn_layer.hc_pre", s.streams0), ("l5_attn", "model.layers.5.hc_attn_layer.hc_pre", s.X),
                           ("l3_mlp", "model.layers.3.hc_mlp_layer.hc_pre", s.X)):
        h = b16(source[pick])
        hc = hy64.HyperConnection(s.w, p, hy64.Num())
        y, gain = hc.pre(h)
        f = h.reshape(len(h), -1)
        r = 1 / np.sqrt((f * f).mean(-1, keepdims=True) + 1e-5)
        m = (f @ hc.fn.T) * r
        scale = np.r_[[hc.s[0]] * 4, [hc.s[1]] * 4]
        ez = (dt(f, hc.fn) * r + 4 * U * np.abs(m)) * np.abs(scale) + 2 * U * (np.abs(m * scale) + np.abs(hc.b))
        a = hy64.sig(m[:, :4] * hc.s[0] + hc.b[:4]) + 1e-6
        ta, tg = ez[:, :4] / 4 + 4 * U * a, ez[:, 4:] / 2 + 4 * U * gain
        update = b16(np.random.default_rng(3).standard_normal((len(h), 3072)) * 2)
        z = hc.post(h, gain, update)
        d.update({f"{tag}.{k}": v for k, v in {
            "fn": F32(hc.fn), "base": F32(hc.b), "scale": F32(hc.s), "streams": F32(h),
            "post_gain": gain, "tol_post_gain": tg, "pre_out": y, "tol_pre_out": np.einsum("ts,tsd->td", ta + 4 * U * a, np.abs(h)),
            "update": F32(update), "post_out": z,
            "tol_post_out": (tg + 2 * U * gain)[:, :, None] * np.abs(update)[:, None] + 2 * U * np.abs(z)}.items()})
    s.save("ihc", d)


def moe(s, L):
    """The router over 600 tokens, two experts with inputs that hit the clamps, and the mixture for tokens whose experts were fetched."""
    p, T = f"model.layers.{L}.mlp", 600
    r, _ = hy64.AttnHalf(s.w, L).step(s.X[:T])
    hc = hy64.HyperConnection(s.w, f"model.layers.{L}.hc_mlp_layer.hc_pre", hy64.Num())
    x = b16(hy64.rms(hc.pre(r)[0], s.w[f"model.layers.{L}.post_attention_layernorm.weight"].astype(f64)))
    gate, bias = s.w[p + ".gate.weight"], s.w[p + ".gate.e_score_correction_bias"]
    index, weight, _ = hy64.router(x, gate, bias)
    score = hy64.sig(x @ gate.astype(f64).T)
    choice, e = score + bias, dt(x, gate.astype(f64)) / 4 + 4 * U
    order = np.sort(-choice, -1)
    last, after = -order[:, 15], -order[:, 16]
    chosen = np.zeros(choice.shape, bool)
    np.put_along_axis(chosen, index, True, -1)
    widest = e.max(-1, keepdims=True)
    ambiguous = np.where(chosen, choice - e <= after[:, None] + widest, choice + e >= last[:, None] - widest)
    o = np.argsort(index, -1)
    index, weight = np.take_along_axis(index, o, -1), np.take_along_axis(weight, o, -1)

    names = lambda: [f"{p}.experts.{k}.{n}_proj.{t}" for k in np.unique(index[-3:]) for n in ("gate", "up", "down")
                     for t in ("weight", "weight_scale", "weight_scale_2")]
    q = s.checkpoint.tensors(f"experts_{L}", names)
    have = {int(k.split(".")[5]) for k in q}
    tokens = [t for t in range(T - 6, T) if set(index[t].tolist()) <= have]
    used = [int(k) for k in np.unique(index[tokens])]
    experts = {k: [hy64.nvfp4(*(q[f"{p}.experts.{k}.{n}_proj.{t}"] for t in ("weight", "weight_scale", "weight_scale_2")))
                   for n in ("gate", "up", "down")] for k in used}
    stats = {}
    hy64.moe(x[tokens], s.w, L, experts, stats)
    z = x[tokens] @ s.w[p + ".routed_expert_down_proj.weight"].astype(f64).T
    d = {"x": F32(x), "topk_index": index.astype(np.int32), "topk_weight": weight,
         "tol_weight": 16 * widest / np.take_along_axis(score, index, -1).sum(-1, keepdims=True) * 3.998 * (1 + weight / 3.998),
         "ambiguous": ambiguous.astype(np.uint8), "moe_token": np.array(tokens, np.int32),
         "latent_in": z, "routed_latent": stats["routed"]}
    inputs = b16(np.concatenate([z[:2], z[:1] * 40, z[1:2] * 120]))
    d["expert_in"], d["expert_id"] = F32(inputs), np.array(used[:2], np.int32)
    for k in used[:2]:
        gW, uW, dW = experts[k]
        g, u = inputs @ gW.T, inputs @ uW.T
        A, B = hy64.silu(np.minimum(g, 10)), np.clip(u, -10, 10)
        a = A * B
        ea = 1.1 * dt(inputs, gW) * np.abs(B) + np.abs(A) * dt(inputs, uW) + 6 * U * np.abs(a)
        d.update({f"expert{k}.out": a @ dW.T, f"expert{k}.tol_out": prop(ea, dW) + dt(a, dW),
                  f"expert{k}.clamped": np.array([(g > 10).sum(-1), (np.abs(u) > 10).sum(-1)], np.int32)})
        for n in ("gate", "up", "down"):
            for t in ("weight", "weight_scale", "weight_scale_2"):
                d[f"expert{k}.{n}.{t}"] = np.atleast_1d(q[f"{p}.experts.{k}.{n}_proj.{t}"])
    s.save(f"moe_l{L}", d)


def engram(s):
    """Layer 1's gate on real table rows, as the BF16 table holds them and rounded to FP8 per row. The rounded rows are given, so
    a kernel is not judged on rounding ties."""
    pfx, T = "model.layers.1.engram_layer.", ROW_TOKENS
    W = lambda k: s.w[pfx + k].astype(f64)
    config = json.loads(s.checkpoint.text("config.json"))["text_config"]
    hashed = hy64.EngramHash(2, s.w[pfx + "lookup_table"], config["engram_layer_head_vocab_sizes"]["2"], config["engram_pad_id"], config["engram_seed"])
    raw = s.checkpoint.rows("engram_rows", pfx + "multi_head_embedding.embedding.weight", hashed.rows(s.ids[:T]))
    h = b16(s.X[:T])
    d = {"layer1.streams": F32(h)}
    root = lambda z: np.sign(z) * np.sqrt(np.maximum(np.abs(z), 1e-6))
    norm = lambda z: np.sqrt((z * z).mean(-1, keepdims=True))
    for tag, rows in (("bf16", raw), ("fp8", hy64.fp8_dyn(raw))):
        rows = rows.astype(np.float32).astype(f64)
        t = {}
        y = hy64.engram(h, rows, s.w, 1, False, t)
        e = t["embeddings"]
        ee = 8 * U * np.abs(e)
        V, vb = W("value_proj.weight"), W("value_proj.bias")
        v = e @ V.T + vb
        rv, ev = norm(v), dt(e, V) + prop(ee, V) + 2 * U * (np.abs(v) + np.abs(vb))
        ts = np.abs(W("unified_pre_gamma")) * (ev + np.abs(v) * np.abs(v * ev).mean(-1, keepdims=True) / rv ** 2) / rv + 8 * U * np.abs(t["signal"])
        tg, to = np.zeros_like(t["gates"]), np.zeros_like(y)
        for c in range(4):
            K, kb, nk = W(f"key_projs.{c}.weight"), W(f"key_projs.{c}.bias"), W(f"norm_key.{c}.weight")
            k = e @ K.T + kb
            rk, ek = norm(k), dt(e, K) + prop(ee, K) + 2 * U * (np.abs(k) + np.abs(kb))
            kn = k / rk * nk
            ekn = np.abs(nk) * (ek + np.abs(k) * np.abs(k * ek).mean(-1, keepdims=True) / rk ** 2) / rk + 8 * U * np.abs(kn)
            q = hy64.rms(h[:, c], W(f"norm_query.{c}.weight"), hy64.F32EPS)
            dot = (kn * q).sum(-1) / np.sqrt(3072)
            ed = (np.sqrt(((ekn * q) ** 2).sum(-1)) + 8 * U * np.sqrt(((kn * q) ** 2).sum(-1))
                  + np.array([dt(kn[i:i + 1], q[i:i + 1])[0, 0] for i in range(T)])) / np.sqrt(3072) + 4 * U * np.abs(dot)
            # The root is steep near 0: an interval, not a derivative.
            tg[:, c] = np.maximum(np.abs(root(dot + ed) - root(dot)), np.abs(root(dot - ed) - root(dot))) / 4 + 4 * U
            sc = W(f"unified_per_hc_scales.{c}")
            to[:, c] = (tg[:, c, None] * np.abs(t["signal"]) + np.abs(t["gates"][:, c, None] + sc) * ts
                        + 4 * U * (np.abs(y[:, c]) + np.abs(sc * t["signal"])))
        d.update({f"layer1.{tag}.{k}": v for k, v in {
            "table_rows": F32(rows), "normed_rows": e, "tol_normed_rows": ee, "gate": t["gates"], "tol_gate": tg,
            "signal": t["signal"], "tol_signal": ts, "residual": y, "tol_residual": to}.items()})
    s.save("engram", d)


def rot_tol(x, pos, theta, ex):
    """Of hy64.rot in FP32: the angle pos * inv_freq is rounded once, then its cos and sin. ex: the error already in x."""
    a = np.abs(pos[:, None] * hy64.inv_freq(theta).astype(f64)).reshape((len(pos),) + (1,) * (x.ndim - 2) + (32,))
    e = np.hypot(x[..., 0::2], x[..., 1::2]) * (a * U + 6 * U) + ex[..., 0::2] + ex[..., 1::2]
    return np.repeat(e, 2, -1)


def indexer(s, L, N=2600):
    """The gated pooling of 4 token keys, and scores and selected earlier groups for queries at the edges. A query's own group is not
    scored. head_weight is before the factor 1 / sqrt(16 * 128). Selected groups ascend, padded with -1."""
    m = hy64.AttnHalf(s.w, L)
    m.step((s.streams0 if L == 0 else s.X)[:N])
    ix, G = m.att.ix, N // 4
    Q = np.array([0, 1, 3, 4, 7, 8, 511, 512, 2043, 2044, 2047, 2048, 2049, 2051, 2052, 2053, 2055, 2056, 2300, 2303, 2304, 2599])
    keys, g = b16(ix.last["token_keys"]), np.arange(G)
    raw = keys[:G * 4].reshape(G, 4, 128)
    v, a0 = raw @ ix.pv.T, raw @ ix.pg.T + ix.ape
    ev = np.stack([dt(raw[:, i], ix.pv) for i in range(4)], 1)
    ea = np.stack([dt(raw[:, i], ix.pg) for i in range(4)], 1) + 2 * U * np.abs(a0)
    a = np.exp(a0 - a0.max(1, keepdims=True))
    a /= a.sum(1, keepdims=True)
    z = (v * a).sum(1)
    ez = (a * ev).sum(1) + (a * np.abs(v)).sum(1) * (2 * ea.max(1) + 10 * U)
    r = np.sqrt((z * z).mean(-1, keepdims=True) + 1e-5)
    k = z / r * ix.pn
    ek = np.abs(ix.pn) / r * (ez + np.abs(z) * np.abs(z * ez).mean(-1, keepdims=True) / r ** 2) + 8 * U * np.abs(k)
    pooled = np.concatenate([k[:, :64], hy64.rot(k[:, 64:], g * 4, ix.theta, f64)], -1)
    tol_pooled = np.concatenate([ek[:, :64], rot_tol(k[:, 64:], g * 4, ix.theta, ek[:, 64:])], -1)
    if not np.allclose(pooled, ix.pool(raw, g), rtol=0, atol=1e-12): raise AssertionError("the pooling disagrees with hy64")
    q, hw, keys_b16 = b16(ix.last["q"][Q]), b16(ix.last["hw"][Q] * np.sqrt(16 * 128)), b16(pooled)
    score = np.zeros((len(Q), G))
    e = np.zeros_like(score)
    for h in range(16):
        d = q[:, h] @ keys_b16.T
        score += hw[:, h, None] / np.sqrt(2048) * np.maximum(d, 0)
        e += np.abs(hw[:, h, None]) / np.sqrt(2048) * (dt(q[:, h], keys_b16) + 20 * U * np.abs(d))
    selected, ambiguous = np.full((len(Q), 511), -1, np.int32), np.zeros(score.shape, np.uint8)
    for i, t in enumerate(Q):
        own = t // 4
        o = np.argsort(-score[i, :own], kind="stable")
        c = np.sort(o[:511])
        selected[i, :len(c)] = c
        if own > 511:
            hi, lo, ei = score[i, o[510]], score[i, o[511]], e[i, :own]
            ambiguous[i, :own] = np.where(np.isin(np.arange(own), c), score[i, :own] - ei <= lo + ei.max(), score[i, :own] + ei >= hi - ei.max())
    s.save(f"indexer_l{L}", {
        "token_key": F32(keys), "pooled": pooled, "tol_pooled": tol_pooled, "value_proj": F32(ix.pv), "gate_proj": F32(ix.pg),
        "intra_group_ape": F32(ix.ape), "pool_norm": F32(ix.pn), "query_position": Q.astype(np.int32), "query": F32(q),
        "head_weight": F32(hw), "group_key": F32(keys_b16), "score": score, "tol_score": e, "selected_prior_groups": selected, "ambiguous": ambiguous})


def attention(s, L, N):
    """latent: the normalised 512 values and the rotated 64 keys of every token. query: after the rotation. The sink is one more
    softmax logit, not scaled by 1/16, whose value is zero."""
    m, t = hy64.AttnHalf(s.w, L), {}
    m.step((s.streams0 if L == 0 else s.X)[:N], t)
    A = m.att
    Q = np.array([0, 3, 4, 511, 2047, 2048, 2051, 2052, 2300, 2599] if A.sparse else [0, 1, 3, 4, 8, 510, 511, 512, 513, 515, 1023, 1399])
    latent, W = b16(A.lat), 2048 if A.sparse else 512
    q = (b16(t["q_a"][Q]) @ A.qb.T).reshape(len(Q), A.H, 256)
    q = b16(np.concatenate([q[..., :192], hy64.rot(q[..., 192:], Q, A.theta, f64)], -1))
    attended, values = np.full((len(Q), W), -1, np.int32), latent[:, :512]
    out, tol = np.zeros((len(Q), A.H, 256)), np.zeros((len(Q), A.H, 256))
    for i, tq in enumerate(Q):
        at = np.arange(max(0, tq - 511), tq + 1)
        if A.sparse: at = np.r_[(t["sel"][tq][:, None] * 4 + np.arange(4)).ravel(), np.arange(tq // 4 * 4, tq + 1)]
        at = at.astype(np.int64)
        attended[i, :len(at)] = at
        for h in range(A.H):
            qt = np.r_[q[i, h, :192] @ A.Wk[h], q[i, h, 192:]]
            eq = np.r_[dt(q[i:i + 1, h, :192], A.Wk[h].T)[0], np.zeros(64)]
            z = latent[at] @ qt / 16
            ez = (dt(latent[at], qt[None])[:, 0] + prop(eq[None], latent[at])[0]) / 16 + 4 * U * np.abs(z)
            k = max(z.max(), A.sink[h])
            e, sink = np.exp(z - k), np.exp(A.sink[h] - k)
            p = e / (e.sum() + sink)
            c = p @ values[at]
            ec = (np.sqrt((p[None] ** 2) @ (values[at] ** 2))[0] * 2 * ez.max() + np.abs(c) * 2 * (p @ ez)
                  + p @ np.abs(values[at]) * 20 * U + dt(p[None], values[at].T)[0])
            out[i, h] = A.Wv[h] @ c
            tol[i, h] = prop(ec[None], A.Wv[h])[0] + dt(c[None], A.Wv[h])[0]
    s.save(f"attention_l{L}", {
        "latent": F32(latent), "query_position": Q.astype(np.int32), "query": F32(q), "attend_position": attended, "sink": F32(A.sink),
        "head_out": out, "tol_head_out": tol})


class Source:
    def __init__(self, out, texts):
        weights = out / "weights"
        weights.mkdir(parents=True, exist_ok=True)
        self.out, self.checkpoint = out, Checkpoint(weights)
        self.ids = token_ids(self.checkpoint, out, texts)
        # What layers 0, 3 and 5 and layer 1's Engram need, without the experts and the 32 GB table.
        self.w = self.checkpoint.tensors("layers", lambda: [
            k for k in self.checkpoint.names() if not k.startswith("vit") and ".experts." not in k and "multi_head" not in k and
            (any(f"model.layers.{L}." in k for L in (0, 3, 5)) or "layers.1.engram_layer" in k)])
        self.streams0 = np.repeat(self.checkpoint.rows("embed", "model.embed_tokens.weight", self.ids)[:, None], 4, 1)
        self.X = layer1_input(self.w, self.streams0, out / "layer1_input.npy")

    def save(self, name, d):
        arrays = {k: np.ascontiguousarray(v) for k, v in d.items()}
        write(self.out / f"{name}.safetensors", {k: (WRITE[v.dtype], v.shape, v.tobytes()) for k, v in arrays.items()})
        print(name, flush=True)


def main():
    repository = Path(__file__).resolve().parents[4]
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--text", nargs="+", default=[repository / "README.md", repository / "docs/gb10_inventory.md"],
                        help=f"UTF-8 files with at least {TOKENS} tokens together; default: two of this repository's documents")
    args = parser.parse_args()
    s = Source(args.directory, args.text)
    ihc(s)
    for L in (3, 5): moe(s, L)
    engram(s)
    for L in (0, 5):
        indexer(s, L)
        attention(s, L, 2600)
    attention(s, 3, 1400)


if __name__ == "__main__":
    main()
