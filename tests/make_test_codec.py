"""Random codec in the real file format: checks the engine, carries no quality."""
import argparse, sys, pathlib
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "tools"))
from skv_format import write_codec, sectors
a = argparse.ArgumentParser(); a.add_argument("out"); a.add_argument("--full", action="store_true", help="Qwen3-4B-sized")
a.add_argument("--interleaved", action="store_true"); a = a.parse_args()
rng = np.random.default_rng(0)
L, nq, hkv, d, r, g, rl = (36, 32, 8, 128, 4096, 256, 1536) if a.full else (5, 8, 4, 32, 512, 64, 320)
D, kq = hkv * d, d ** -0.5
layers = [dict(WK=rng.normal(size=(hkv, d, rl)) * kq * .02, WV=rng.normal(size=(hkv, d, rl)) * .02,
               E=rng.normal(size=(2 * D, rl)) * 6 / (2 * D * L * rl / r) ** .5,
               cK=rng.normal(size=(hkv, d)) * kq * .1, cV=rng.normal(size=(hkv, d)) * .1,
               mu=rng.normal(size=(hkv, d))) for _ in range(L)]
rh = d // 2 if a.full else d // 2 - 4          # small case also covers partly rotated heads
write_codec(a.out, layers, rng.normal(size=r), sectors(L, r, g), list(range(L)), nq=nq, hkv=hkv, d=d, r=r, g=g, rl=rl,
            freq=1e6 ** (-np.arange(rh) / rh), split=not a.interleaved, kq=kq, pos_limit=0, model="random test codec")
