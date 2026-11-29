"""Validation of momentum-space tropical sampling (momtrop.py).

1. Each scalar integrand sampled with its own graph: N(k) must be exactly 1
   and the estimate must match the reference.
2. Massive kite sampled with the massless kite graph: N(k) is non-trivial
   (bounded by 1), the estimate must still match.
3. UV-subtracted bubble (a signed integrand with a local counterterm, not a
   single graph) sampled with bubble propagators of power 1.25.

Run:  .venv/bin/python validate_momtrop.py
"""

import warnings

import numpy as np

import integrands as I
from momtrop import MomentumTropical, bubble_sampling_graph

warnings.simplefilter("ignore", category=RuntimeWarning)
N = 2_000_000


def report(label, w, ref):
    est, err = w.mean(), w.std() / np.sqrt(len(w))
    print(f"   {label:44s} {est:+.6f} +- {err:.1e}  ref {ref:+.6f}  pull {(est - ref) / err:+.2f}  "
          f"rel sd/sample {w.std() / abs(ref):.3f}  max|w|/|mean| {np.abs(w).max() / abs(est):.1f}")


def main():
    by_name = {it.name: it for it in I.all_integrands()}
    print("1. scalar integrands with their own sampling graph")
    for name, it in by_name.items():
        if "graph" not in it.meta:
            continue
        mt = MomentumTropical(it.meta["graph"](), it.momentum_integrand)
        rng = np.random.default_rng(0)
        Nk = mt.numerator(mt.ts.sample(10000, rng), rng)
        print(f"   {name}: max |N(k) - 1| = {np.abs(Nk - 1).max():.1e}")
        report(name, mt.weights(N, seed=1), it.reference)

    print("\n2. massive kite, sampled with the massless kite graph")
    mt = MomentumTropical(by_name["kite_massless"].meta["graph"](), by_name["kite_m1"].momentum_integrand)
    report("kite_m1 via massless graph", mt.weights(N, seed=2), by_name["kite_m1"].reference)

    print("\n3. UV-subtracted bubble, sampled with bubble propagators^1.25")
    b = by_name["bubble_uv_sub"]
    mt = MomentumTropical(bubble_sampling_graph(), b.momentum_integrand)
    report("bubble_uv_sub", mt.weights(N, seed=3), b.reference)


if __name__ == "__main__":
    main()
