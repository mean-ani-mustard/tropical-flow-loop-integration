"""Validation of the Minkowski (time-ordered / LTD) integrands of ltd.py.

1. Euclidean region (all external energies 0): the 3L-dimensional integrand must
   reproduce the 4D Euclidean triangle and massive kite of integrands.py.
2. Minkowski triangles below threshold: compare with 2D quadrature of the
   Feynman-parameter form (Minkowski metric).
3. Minkowski kites below threshold: references from VEGAS in Feynman parameters
   (these are the numbers quoted in ltd.KITE_MINK_REFERENCES), checked against
   momentum-space tropical sampling of the 6D integrand.
4. Above threshold (contour deformation): the deformed Feynman-parameter result
   must not depend on its deformation strength; the deformed momentum-space result
   must agree with it, for two strengths; the deformation must give Im(C+P) < 0 near
   every threshold surface and stay on the principal branch of every E_e.
   Section 4 takes ~5 min (the 4D VEGAS reference for the kite).

Run:  .venv/bin/python validate_ltd.py   (~7 min)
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


def report_complex(label, w, ref, ref_err=0j):
    est, n = w.mean(), len(w)
    er, ei = np.hypot(w.real.std() / np.sqrt(n), ref_err.real), np.hypot(w.imag.std() / np.sqrt(n), ref_err.imag)
    print(f"   {label:34s} {est.real:+.5f}{est.imag:+.5f}i  ref {ref.real:+.5f}{ref.imag:+.5f}i  "
          f"pulls {(est.real - ref.real) / er:+.2f}, {(est.imag - ref.imag) / ei:+.2f}i  "
          f"rel sd/sample {np.sqrt(np.mean(np.abs(w - est) ** 2)) / abs(ref):.2f}")


def vegas_complex(f, d, seed=0):
    np.random.seed(seed)
    integ = vegas.Integrator(d * [[0.0, 1.0]])
    F = vegas.lbatchintegrand(lambda x: (lambda v: np.stack([v.real, v.imag], 1))(f(np.asarray(x))))
    integ(F, nitn=15, neval=200_000)
    r = integ(F, nitn=10, neval=1_000_000)
    return complex(r[0].mean, r[1].mean), complex(r[0].sdev, r[1].sdev)


def above_threshold():
    from scipy import integrate

    print("\n4. Above threshold")
    cases = [ltd.triangle_graph(p2=(1.7, -0.4, 0.0, 0.6), allow_above=True),
             ltd.triangle_graph(p1=(2.4, 0.3, 0.0, 0.0), p2=(0.3, -0.5, 0.2, 0.0), allow_above=True),
             ltd.kite_graph(p=(2.5, 0.5, 0.0, 0.0), allow_above=True)]
    for nm, g in zip(["triangle_above", "triangle_above2", "kite_above"], cases):
        src, depth = g.find_source()
        print(f"   {nm}: channels above threshold {[f'{g.subsets[i]:b}' for i in g.above]}, "
              f"source depth {depth:.3f} (max of C+P there)")
        refs = {}
        for lam in ([0.3, 1.0] if g.L == 1 else [0.3, 0.8]):
            if g.L == 1:
                refs[lam] = (ltd.triangle_above_reference(g, lam), 0j)
            else:
                refs[lam] = vegas_complex(g.parametric_deformed(lam), g.n - 1)
            print(f"      Feynman parameters, lam = {lam}: {refs[lam][0]:.7f} +- {refs[lam][1]:.1e}")
        ref, ref_err = refs[max(refs)]
        K = np.random.default_rng(0).normal(size=(400_000, 3 * g.L)) * 1.5 + src
        for lam in [0.5, 0.8]:
            g.set_deformation(lam=lam, source=src)
            imax, nnear = g.min_imag_on_thresholds(K)
            print(f"      momentum space, lam = {lam}: max Im(C+P) near thresholds {imax:.3f} ({nnear} points), "
                  f"min Re(q^2)+m^2 {g.branch_margin(K):.3f}")
            w = MomentumTropical(g.sampling_graph(), g.integrand).weights(8 * N if g.L == 2 else 2 * N, 5)
            report_complex(f"{nm}, lam = {lam}", w, ref, ref_err)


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

    above_threshold()


if __name__ == "__main__":
    main()
