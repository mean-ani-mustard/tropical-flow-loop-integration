"""Validation of the Minkowski (time-ordered / LTD) integrands of ltd.py.

1. Euclidean region (all external energies 0): the 3L-dimensional integrand must
   reproduce the 4D Euclidean triangle and massive kite of integrands.py.
2. Minkowski triangles below threshold: compare with 2D quadrature of the
   Feynman-parameter form (Minkowski metric).
3. Minkowski kites below threshold: references from VEGAS in Feynman parameters
   (these are the numbers quoted in ltd.KITE_MINK_REFERENCES), checked against
   momentum-space tropical sampling of the 6D integrand.

Run:  .venv/bin/python validate_ltd.py
"""

import warnings

import numpy as np
import vegas

import integrands as I
import ltd
from momtrop import MomentumTropical

warnings.simplefilter("ignore", category=RuntimeWarning)
N = 2_000_000


def report(label, w, ref, ref_err=0.0):
    est, err = w.mean(), w.std() / np.sqrt(len(w))
    tot = np.hypot(err, ref_err)
    print(f"   {label:34s} {est:.6f} +- {err:.1e}  ref {ref:.6f}  pull {(est - ref) / tot:+.2f}  "
          f"rel sd/sample {w.std() / ref:.3f}")


def vegas_reference(graph, seed=0):
    pg = graph.parametric()
    np.random.seed(seed)
    integ = vegas.Integrator((pg.n - 1) * [[0.0, 1.0]])
    f = vegas.lbatchintegrand(lambda x: pg.simplex_integrand(np.asarray(x)))
    integ(f, nitn=15, neval=200_000)
    r = integ(f, nitn=10, neval=2_000_000)
    return r.mean, r.sdev, r.Q


def main():
    print("1. Euclidean region via the 3L-dimensional integrand")
    t = ltd.triangle_graph(p1=(0, 1, 0, 0), p2=(0, 0, 1.5, 0))
    report("triangle_m1", MomentumTropical(t.sampling_graph(), t.integrand).weights(N, 1), I.triangle(1.0).reference)
    k = ltd.kite_graph(p=(0, 1, 0, 0))
    report("kite_m1", MomentumTropical(k.sampling_graph(), k.integrand).weights(N, 2), I.KITE_M1_REFERENCE, 1.8e-5)

    print("\n2. Minkowski triangles vs Feynman-parameter quadrature")
    for it in ltd.all_ltd_integrands()[:2]:
        g = it.meta["ltd"]
        report(it.name, MomentumTropical(g.sampling_graph(), g.integrand).weights(N, 3), it.reference)

    print("\n3. Minkowski kites: VEGAS reference in Feynman parameters vs momentum-space sampling")
    for nm, g in [("kite_mink", ltd.kite_graph()), ("kite_mink_near", ltd.kite_graph(p=(2.0, 0.4, 0.0, 0.0)))]:
        ref, err, Q = vegas_reference(g)
        print(f"   {nm}: p^2 = {ltd.minkowski_sq(-g.c[1]):.3f}, VEGAS reference {ref:.7f} +- {err:.1e} (Q = {Q:.2f})")
        report(nm, MomentumTropical(g.sampling_graph(), g.integrand).weights(4 * N, 4), ref, err)


if __name__ == "__main__":
    main()
