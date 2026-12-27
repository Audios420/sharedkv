"""Fit a shared cross-layer codec to a capture and write it as GGUF.

    python tools/fit_codec.py capture.gguf model.gguf codec.gguf [--code-width 4096 ...]

This is the closed-form fit only. The paper reports it is NOT enough for reliable long
generation: the codec then needs distillation against the full model (see README).
"""
import argparse, math
import numpy as np
import gguf
from skv_format import sectors, slice_index, write_codec

STEP = 0.3352          # best uniform 16-level step for a unit normal (Max, 1960)
GAIN = 2 / STEP        # code levels are 2 apart


def quant(h):
    return np.clip(2 * np.rint((h + 15) / 2) - 15, -15, 15).astype(np.float32)


def field(r, key, default=None):
    f = r.get_field(key)
    return default if f is None else f.contents()


def sqrt_psd(A):
    w, U = np.linalg.eigh(A)
    w = np.maximum(w, 1e-4 * max(w.mean(), 1e-12)) ** .5
    return (U * w) @ U.T, (U / w) @ U.T


def rotate(mu, pos, freq, split):
    """mu [hkv, d] rotated to each position -> [T, hkv, d]"""
    rh = len(freq)
    out = np.repeat(mu[None], len(pos), 0)
    if rh == 0:
        return out
    a, b = (slice(0, rh), slice(rh, 2 * rh)) if split else (slice(0, 2 * rh, 2), slice(1, 2 * rh, 2))
    ang = pos[:, None].astype(np.float64) * freq
    c, s = np.cos(ang)[:, None], np.sin(ang)[:, None]
    out[..., a], out[..., b] = mu[:, a] * c - mu[:, b] * s, mu[:, a] * s + mu[:, b] * c
    return out


def rope_freq(model, d, has_rope):
    if not has_rope:
        return np.zeros(0)
    arch = field(model, "general.architecture")
    n_rot = int(field(model, f"{arch}.rope.dimension_count", d))
    base = float(field(model, f"{arch}.rope.freq_base", 10000.0))
    f = base ** (-np.arange(0, n_rot, 2) / n_rot)
    kind = field(model, f"{arch}.rope.scaling.type", "none")
    if kind == "linear":
        f = f / float(field(model, f"{arch}.rope.scaling.factor", 1.0))
    elif kind not in ("none", None):
        raise SystemExit(f"rope scaling '{kind}' is not supported yet")
    for t in model.tensors:
        if t.name == "rope_freqs.weight":          # Llama 3 style per-pair factors
            f = f / np.asarray(t.data, dtype=np.float64).ravel()[: len(f)]
    return f


def output_weight(model, layer, nq, d):
    for t in model.tensors:
        if t.name == f"blk.{layer}.attn_output.weight":
            W = gguf.quants.dequantize(t.data, t.tensor_type).astype(np.float64)   # [embd, nq*d]
            return W.reshape(W.shape[0], nq, d)
    return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("capture"); p.add_argument("model"); p.add_argument("out")
    p.add_argument("--code-width", type=int, default=4096)
    p.add_argument("--global-width", type=int, default=256)
    p.add_argument("--layer-width", type=int, default=1536)
    p.add_argument("--ridge", type=float, default=1e-3)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    r, g, rl = a.code_width, a.global_width, a.layer_width
    if any(x % 64 for x in (r, g, rl)) or not 0 < g < rl <= r:
        raise SystemExit("widths must be multiples of 64 with 0 < global < layer <= code")
    rng = np.random.default_rng(a.seed)

    cap, model = gguf.GGUFReader(a.capture), gguf.GGUFReader(a.model)
    T = {t.name: t for t in cap.tensors}
    ids, chunk = [int(x) for x in field(cap, "capture.layers")], int(field(cap, "capture.chunk"))
    split = bool(field(cap, "capture.rope_split"))
    pos = np.asarray(T["pos"].data).ravel()
    def get(n, l):                                                # [tokens, heads, d]
        x = np.asarray(T[f"{n}cur-{l}"].data)
        return x.reshape(x.shape[-3:])
    N, nq, d = get("Q", ids[0]).shape
    hkv, L = get("K", ids[0]).shape[1], len(ids)
    D, G, kq = 2 * hkv * d, nq // hkv, d ** -0.5
    freq = rope_freq(model, d, bool(field(cap, "capture.has_rope")))
    use = np.arange(N) % chunk >= 4                               # first tokens of a chunk stay exact
    held = (np.arange(N) // chunk) == (N // chunk - 1) // 2       # one whole chunk held out
    tr, te = np.flatnonzero(use & ~held), np.flatnonzero(use & held)
    print(f"{L} KV layers, {len(tr)} training and {len(te)} held-out tokens; exact cache "
          f"{L * D * 2 / 1024:.1f} KB/token -> {r / 2048:.1f} KB/token ({L * D * 4 / r:.0f}x)")
    if len(tr) < 2 * r:
        print(f"note: use at least {2 * r} tokens for this code width; this fit will be rough")

    # 1. common scale: remove the rotated mean, weight by how attention uses each direction
    frame, Y = [], []
    for l in ids:
        k, v, q = (get(n, l).astype(np.float32) for n in "KVQ")
        unrot = np.zeros((hkv, d))
        for s in range(0, len(tr), 4096):                         # inverse rotation = negative position
            t = tr[s:s + 4096]
            unrot += sum_unrotated(k[t], pos[t], freq, split)
        mu = unrot / len(tr)
        res = (k - rotate(mu, pos, freq, split)).astype(np.float32)
        Wo = output_weight(model, l, nq, d)
        LK, LKi, LV, LVi = (np.empty((hkv, d, d)) for _ in range(4))
        for h in range(hkv):
            qq = q[tr][:, h * G:(h + 1) * G].reshape(-1, d).astype(np.float64)
            LK[h], LKi[h] = sqrt_psd(qq.T @ qq / len(tr))
            Av = np.eye(d) if Wo is None else sum(Wo[:, i].T @ Wo[:, i] for i in range(h * G, (h + 1) * G))
            LV[h], LVi[h] = sqrt_psd(Av)
        yk = np.einsum("thd,hde->the", res, LK, optimize=True).reshape(N, -1)
        yv = np.einsum("thd,hde->the", v, LV, optimize=True).reshape(N, -1)
        wk, wv = 1 / max(yk[tr].std(), 1e-12), 1 / max(yv[tr].std(), 1e-12)
        y = np.concatenate([yk * wk, yv * wv], 1).astype(np.float32)
        c = y[tr].mean(0)
        frame.append(dict(mu=mu, LK=LK, LKi=LKi, LV=LV, LVi=LVi, wk=wk, wv=wv, c=c))
        Y.append(y - c)
    Ytr, Yte = [y[tr] for y in Y], [y[te] for y in Y]
    del Y

    # 2. start: principal directions of the residual, first global, then around the ring
    sec = sectors(L, r, g)
    I = [slice_index(s, r, g, rl) for s in sec]
    member = np.zeros((L, r), bool)
    for l in range(L):
        member[l, I[l]] = True
    Z, R = np.zeros((len(tr), r), np.float32), [y.copy() for y in Ytr]
    edges = [(s, min(s + 256, g)) for s in range(0, g, 256)] + [(s, min(s + 128, r)) for s in range(g, r, 128)]
    for lo, hi in edges:
        # sectors are 64-aligned, so a block can be half active in a layer; split those
        for s in ([lo] if (member[:, lo:hi].all(1) == member[:, lo:hi].any(1)).all() else range(lo, hi, 64)):
            e = hi if s == lo and (member[:, lo:hi].all(1) == member[:, lo:hi].any(1)).all() else s + 64
            act, m = np.flatnonzero(member[:, s]), e - s
            if not len(act):
                continue
            Q = rng.normal(size=(len(tr), min(m + 16, len(tr)))).astype(np.float32)
            for _ in range(3):
                Q = np.linalg.qr(sum(R[l] @ (R[l].T @ Q) for l in act))[0]
            B = sum((R[l].T @ Q).T @ (R[l].T @ Q) for l in act)
            U = (Q @ np.linalg.eigh(B)[1][:, ::-1])[:, :m]
            z = quant(U / np.maximum(U.std(0), 1e-12) * GAIN)
            Z[:, s:s + z.shape[1]] = z
            P = np.linalg.solve(z.T @ z + 1e-3 * len(tr) * np.eye(z.shape[1]), z.T).astype(np.float32)
            for l in act:
                R[l] -= z @ (P @ R[l])
    del R

    def decoder(Z):
        out = []
        for l in range(L):
            z = Z[:, I[l]].astype(np.float64)
            A = z.T @ z
            A[np.diag_indices(rl)] += a.ridge * np.trace(A) / rl
            out.append(np.linalg.solve(A, z.T @ Ytr[l]).astype(np.float32))
        return out

    def encode(Ys, E):
        h = np.zeros((len(Ys[0]), r), np.float32)
        for l in range(L):
            h[:, I[l]] += Ys[l] @ E[l]
        return h

    def error(Ys, Z, Dm):
        return sum(((y - Z[:, i] @ m) ** 2).sum() for y, i, m in zip(Ys, I, Dm)) / sum((y ** 2).sum() for y in Ys)

    # 3. encoder: pseudo-inverse of the decoder limited to each slice, polished by conjugate
    #    gradients and stopped on held-out error; then rescale, round and refit the decoder
    best = None
    Dm = decoder(Z)
    for rnd in range(a.rounds):
        A = np.zeros((r, r))
        for l in range(L):
            A[np.ix_(I[l], I[l])] += Dm[l] @ Dm[l].T.astype(np.float64)
        A[np.diag_indices(r)] += 1e-4 * np.trace(A) / r
        inv = np.linalg.inv(A).astype(np.float32)
        full = [Dm[l].T @ inv[I[l]] for l in range(L)]            # may use every coordinate
        target = sum(Ytr[l] @ full[l] for l in range(L))
        E = [full[l][:, I[l]].copy() for l in range(L)]
        lam = a.ridge * sum((y ** 2).sum() for y in Ytr) / (L * D)
        res = target - encode(Ytr, E)
        grad = [Ytr[l].T @ res[:, I[l]] - lam * E[l] for l in range(L)]
        dirn, gg = [x.copy() for x in grad], sum((x ** 2).sum() for x in grad)
        for it in range(13):
            if it % 4 == 0:
                h = encode(Ytr, E)
                scale = GAIN / np.maximum(h.std(0), 1e-12)
                Es = [E[l] * scale[I[l]] for l in range(L)]
                Dq = decoder(quant(h * scale))
                e = error(Yte, quant(encode(Yte, Es)), Dq)
                print(f"round {rnd + 1} step {it:2d}: held-out error {e:.4f}")
                if best is None or e < best[0]:
                    best = (e, Es, Dq)
            Ad = encode(Ytr, dirn)
            den = (Ad ** 2).sum() + lam * sum((x ** 2).sum() for x in dirn)
            if den <= 0 or gg <= 0:
                break
            al = gg / den
            res -= al * Ad
            for l in range(L):
                E[l] += al * dirn[l]
            grad = [Ytr[l].T @ res[:, I[l]] - lam * E[l] for l in range(L)]
            g2 = sum((x ** 2).sum() for x in grad)
            dirn = [n + g2 / gg * o for n, o in zip(grad, dirn)]
            gg = g2
        Dm = best[2]
    e, E, Dm = best

    # 4. fold the scaling into the matrices and write
    layers, bias = [], np.zeros(r)
    for l, f in enumerate(frame):
        DK, DV = np.split(Dm[l].reshape(rl, 2 * hkv, d).transpose(1, 2, 0).astype(np.float64), 2)
        ck, cv = f["c"].reshape(2, hkv, d).astype(np.float64)
        EK, EV = np.split(E[l].reshape(2 * hkv, d, rl).astype(np.float64), 2)
        bias[I[l]] -= f["c"] @ E[l]
        layers.append(dict(
            WK=kq / f["wk"] * f["LKi"] @ DK, cK=kq / f["wk"] * np.einsum("hde,he->hd", f["LKi"], ck), mu=f["mu"],
            WV=1 / f["wv"] * f["LVi"] @ DV, cV=1 / f["wv"] * np.einsum("hde,he->hd", f["LVi"], cv),
            E=np.concatenate([f["wk"] * f["LK"] @ EK, f["wv"] * f["LV"] @ EV])))
    write_codec(a.out, layers, bias, sec, ids, nq=nq, hkv=hkv, d=d, r=r, g=g, rl=rl, freq=freq, split=split, kq=kq,
                pos_limit=int(field(cap, "capture.max_position")), model=field(model, "general.name", a.model))
    print(f"wrote {a.out}; weighted held-out error {e:.4f} (0 = perfect, 1 = no information)")


def sum_unrotated(k, pos, freq, split):
    rh, out = len(freq), k.astype(np.float64)
    if rh:
        a, b = (slice(0, rh), slice(rh, 2 * rh)) if split else (slice(0, 2 * rh, 2), slice(1, 2 * rh, 2))
        ang = pos[:, None].astype(np.float64) * freq
        c, s = np.cos(ang)[:, None], np.sin(ang)[:, None]
        x, y = out[..., a].copy(), out[..., b].copy()
        out[..., a], out[..., b] = x * c + y * s, y * c - x * s
    return out.sum(0)


if __name__ == "__main__":
    main()
