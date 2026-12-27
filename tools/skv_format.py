"""Codec file format: an ordinary GGUF file with F16/F32 tensors."""
import numpy as np
import gguf


def sectors(L, r, g):
    """Start of each layer's ring sector, spaced evenly and aligned to 64 coordinates."""
    span = r - g
    return [int(g + (64 * round(l * span / (64 * L))) % span) for l in range(L)]


def slice_index(s, r, g, rl):
    """Absolute coordinates read by a layer whose sector starts at s."""
    return np.concatenate([np.arange(g), g + (s - g + np.arange(rl - g)) % (r - g)])


def _f16(blocks):
    """Scale each leading block to peak 1, so half precision keeps small values."""
    peak = np.abs(blocks).reshape(len(blocks), -1).max(1)
    peak[peak == 0] = 1
    return (blocks / peak.reshape(-1, *[1] * (blocks.ndim - 1))).astype(np.float16), peak.astype(np.float32)


def write_codec(path, layers, bias, sector, layer_ids, *, nq, hkv, d, r, g, rl, freq, split, kq, pos_limit, model):
    w = gguf.GGUFWriter(path, "skv-codec")
    w.add_name(f"sharedkv codec for {model}")
    for k, v in dict(version=1, n_head=nq, n_head_kv=hkv, head_dim=d, code_width=r, global_width=g, layer_width=rl,
                     rope_pairs=len(freq), rope_split=int(split), position_limit=pos_limit).items():
        w.add_uint32(f"skv.{k}", int(v))
    w.add_float32("skv.kq_scale", float(kq))
    w.add_array("skv.layers", [int(x) for x in layer_ids])
    w.add_array("skv.sectors", [int(x) for x in sector])
    f32 = lambda x: np.ascontiguousarray(x, dtype=np.float32)
    w.add_tensor("rope_freq", f32(freq))
    w.add_tensor("bias", f32(bias))
    eo = np.r_[np.arange(0, rl, 2), np.arange(1, rl, 2)]      # shader order: even, then odd
    for i, l in enumerate(layers):
        for name, x in (("wk", l["WK"]), ("wv", l["WV"]), ("enc", l["E"].reshape(2 * hkv, d, rl))):
            h, s = _f16(np.asarray(x)[..., eo])
            w.add_tensor(f"layer.{i}.{name}", np.ascontiguousarray(h.reshape(-1, rl)))
            w.add_tensor(f"layer.{i}.{name}_scale", s)
        for name, x in (("ck", l["cK"]), ("cv", l["cV"]), ("mu", l["mu"])):
            w.add_tensor(f"layer.{i}.{name}", f32(x))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
