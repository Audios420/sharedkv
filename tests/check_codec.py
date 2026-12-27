"""Independent check of a fitted codec: rebuild keys/values in NumPy straight from the GGUF
file and compare them with the capture.   check_codec.py capture.gguf codec.gguf"""
import sys, numpy as np, gguf
cap, cod = gguf.GGUFReader(sys.argv[1]), gguf.GGUFReader(sys.argv[2])
F = lambda r, k: r.get_field(k).contents()
A = {t.name: np.asarray(t.data) for t in cap.tensors}; C = {t.name: np.asarray(t.data).astype(np.float64) for t in cod.tensors}
hkv, d, r, g, rl = (int(F(cod, "skv." + k)) for k in ("n_head_kv", "head_dim", "code_width", "global_width", "layer_width"))
w, split, kq = C["rope_freq"], F(cod, "skv.rope_split"), F(cod, "skv.kq_scale")
ids, sec, chunk = F(cod, "skv.layers"), F(cod, "skv.sectors"), F(cap, "capture.chunk")
pos = A["pos"].ravel(); N = len(pos); held = (np.arange(N) // chunk == (N // chunk - 1) // 2) & (np.arange(N) % chunk >= 4)
pos = pos[held]; n = len(pos); rh = len(w); D = hkv * d
eo = np.r_[np.arange(0, rl, 2), np.arange(1, rl, 2)]
def mean(i):
    m = C[f"layer.{i}.mu"]; m = m.reshape(hkv, d); o = np.repeat(m[None], n, 0)
    ang = pos[:, None] * w; a = np.arange(rh) if split else 2 * np.arange(rh); b = a + (rh if split else 1)
    z = (m[:, a] + 1j * m[:, b]) * np.exp(1j * ang)[:, None]; o[..., a], o[..., b] = z.real, z.imag
    return o
get = lambda k, l: A[f"{k}cur-{l}"].reshape(N, -1, d)[held].astype(np.float64)
h = np.repeat(C["bias"][None], n, 0); I = [np.r_[np.arange(g), g + (s - g + np.arange(rl - g)) % (r - g)][eo] for s in sec]
M = [mean(i) for i in range(len(ids))]
for i, l in enumerate(ids):
    x = np.concatenate([(get("K", l) - M[i]).reshape(n, D), get("V", l).reshape(n, D)], 1)
    h[:, I[i]] += x @ (C[f"layer.{i}.enc"].reshape(2 * D, rl) * np.repeat(C[f"layer.{i}.enc_scale"].ravel(), d)[:, None])
z = np.clip(2 * np.rint((h + 15) / 2) - 15, -15, 15)
print("codes at the clip limit: %.2f%%" % (100 * (abs(z) == 15).mean()))
for i, l in enumerate(ids):
    dec = lambda k, c: np.einsum("tc,hdc->thd", z[:, I[i]], C[f"layer.{i}.{k}"].reshape(hkv, d, rl) * C[f"layer.{i}.{k}_scale"].reshape(hkv, 1, 1)) + C[f"layer.{i}.{c}"].reshape(hkv, d)
    K, V = dec("wk", "ck") / kq + M[i], dec("wv", "cv")
    G = get("Q", l).shape[1] // hkv; q = get("Q", l)[-1]; ex = np.zeros(n, bool); ex[-128:] = True
    def att(k, v):
        k = np.repeat(k, G, 1); s = np.einsum("hd,thd->th", q, k) * kq; s = np.exp(s - s.max(0)); return np.einsum("th,thd->hd", s / s.sum(0), np.repeat(v, G, 1))
    k0, v0 = get("K", l), get("V", l); K[ex], V[ex] = k0[ex], v0[ex]
    a, b = att(k0, v0), att(K, V); cos = (a * b).sum() / np.linalg.norm(a) / np.linalg.norm(b)
    print(f"layer {l}: key error {((K-k0)[~ex]**2).sum()/((k0-M[i])[~ex]**2).sum():.3f}, value error {((V-v0)[~ex]**2).sum()/(v0[~ex]**2).sum():.3f}, attention output cosine {cos:.4f}")
