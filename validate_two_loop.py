"""Validation for the tropical sampler and the two-loop references.

1. For every graph: plain-MC integral of f^tr over the simplex vs the I_trop the
   sector recursion predicts (tests the generalized-permutahedron assumption).
2. Massless kite: tropical estimate vs the exact 6 zeta(3).
3. Massive kite (no closed form): reference from production VEGAS (adaptive,
   stratified) in Feynman-parameter space, cross-checked with tropical sampling.

Run:  .venv/bin/python validate_two_loop.py
"""

import warnings

import numpy as np
import vegas

import integrands as I
from tropical import TropicalSampler

warnings.simplefilter("ignore", category=RuntimeWarning)


def main():
    print("1. tropical volume: MC of f^tr over the simplex vs recursion")
    samplers = {}
    for name, g, ref in I.parametric_problems():
        ts = TropicalSampler(g)
        samplers[name] = (ts, g, ref)
        mc, err, itr = ts.check_tropical_volume()
        print(f"   {name:22s} L={g.L} n={g.n}  #U={len(g.U_poly[1])} #F={len(g.F_poly[1])}  "
              f"MC {mc:.4f} +- {err:.4f}  recursion {itr:.4f}  pull {(mc - itr) / err:+.2f}")

    print("\n2./3. two-loop values")
    for name in ["kite_massless", "kite_m1"]:
        ts, g, ref = samplers[name]
        w = ts.weights(10_000_000, seed=7)
        est, err = w.mean(), w.std() / np.sqrt(len(w))
        integ = vegas.Integrator((g.n - 1) * [[0.0, 1.0]])
        f = vegas.lbatchintegrand(lambda x: g.simplex_integrand(np.asarray(x)))
        integ(f, nitn=10, neval=200_000)
        r = integ(f, nitn=20, neval=1_000_000)
        line = f"   {name:14s} tropical {est:.6f} +- {err:.1e}   VEGAS {r.mean:.6f} +- {r.sdev:.1e} (Q={r.Q:.2f})"
        if ref is not None:
            line += f"   exact {ref:.6f}  pulls {(est - ref) / err:+.2f}, {(r.mean - ref) / r.sdev:+.2f}"
        else:
            line += f"   tropical-VEGAS pull {(est - r.mean) / np.hypot(err, r.sdev):+.2f}"
        print(line)


if __name__ == "__main__":
    main()
