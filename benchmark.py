"""Benchmark plain MC, VEGAS and a normalizing flow on the toy integrands.

Every method gets the same number of evaluation samples after training, so the
key number is the relative standard deviation per sample, sd(w)/|I|: the error
on N samples is that divided by sqrt(N). Lower is better; 1/(that)^2 is the
speed-up factor in samples needed for a fixed precision.

Run:  .venv/bin/python benchmark.py [--quick]
"""

import argparse
import json
import time
import warnings

warnings.simplefilter("ignore", category=RuntimeWarning)

import numpy as np
import vegas

import integrands as I
from flow import flow_weights, train_flow
from tropical import TropicalSampler
from sector_flow import MomentumSectorTable, sector_hybrid_weights, train_sector_hybrid
from momtrop import MomentumTropical, bubble_sampling_graph
from momentum_flow import full_hybrid_weights, train_full_hybrid


def summarize(method, w, ref, n_train, seconds):
    est, sd = w.mean(), w.std(ddof=1)
    err = sd / np.sqrt(len(w))
    absw = np.abs(w)
    return dict(
        method=method, estimate=est, error=err, pull=(est - ref) / err,
        rel_sd_per_sample=sd / abs(ref),
        unweighting_eff=absw.mean() / absw.max(),
        train_evals=n_train, eval_samples=len(w), seconds=seconds,
    )


def run_plain(f, d, n, seed):
    t0 = time.time()
    w = f(np.random.default_rng(seed).random((n, d)))
    return w, 0, time.time() - t0


def run_vegas(f, d, n, seed, train_iters=15, train_neval=40_000):
    """VEGAS adapts its grid for train_iters iterations, then we freeze it and
    draw n i.i.d. weighted samples from the frozen map (no stratification), so
    its numbers are directly comparable with the flow's."""
    t0 = time.time()
    np.random.seed(seed)
    integ = vegas.Integrator(d * [[0.0, 1.0]])
    batch_f = vegas.lbatchintegrand(lambda x: f(np.asarray(x)))
    integ(batch_f, nitn=train_iters, neval=train_neval)  # adaptation only
    vmap = integ.map
    y = np.random.default_rng(seed).random((n, d))
    x = np.empty_like(y)
    jac = np.empty(n)
    vmap.map(y, x, jac)
    w = f(x) * jac
    return w, train_iters * train_neval, time.time() - t0


def run_flow(f, d, n, seed, epochs=300, batch=4096):
    t0 = time.time()
    flow, hist = train_flow(f, d, epochs=epochs, batch=batch, seed=seed)
    w = flow_weights(flow, f, n, seed=seed + 1)
    return w, epochs * batch, time.time() - t0, hist


def uv_scaling_check():
    """Pointwise UV check: |k|^4 |g(k)| along a ray must go to 0 for the
    subtracted bubble (local finiteness) but tend to a constant without the
    counterterm (log divergence)."""
    b = I.bubble_uv_subtracted()
    g_sub, g_raw = b.momentum_integrand, I.bubble_unsubtracted_g()
    n = np.array([0.3, -0.5, 0.7, 0.4])
    n /= np.linalg.norm(n)
    rows = []
    for lam in [1e1, 1e2, 1e3, 1e4, 1e5]:
        k = (lam * n)[None, :]
        rows.append(dict(k=lam, subtracted=float(lam**4 * abs(g_sub(k)[0])),
                         unsubtracted=float(lam**4 * abs(g_raw(k)[0]))))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small budgets for a smoke test")
    ap.add_argument("--n-eval", type=int, default=400_000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    n = 20_000 if args.quick else args.n_eval
    epochs = 40 if args.quick else 300
    vegas_iters = 3 if args.quick else 15

    print("UV scaling check, |k|^4 |g| along a ray:")
    scaling = uv_scaling_check()
    for r in scaling:
        print(f"  |k| = {r['k']:8.0e}   subtracted {r['subtracted']:.3e}   unsubtracted {r['unsubtracted']:.3e}")

    results = []
    for it in I.all_integrands():
        print(f"\n== {it.name}: {it.description}\n   reference = {it.reference:.10f}")
        w, nt, s = run_plain(it, it.dim, n, args.seed)
        results.append(dict(integrand=it.name, reference=it.reference, **summarize("plain MC", w, it.reference, nt, s)))
        w, nt, s = run_vegas(it, it.dim, n, args.seed, train_iters=vegas_iters)
        results.append(dict(integrand=it.name, reference=it.reference, **summarize("VEGAS", w, it.reference, nt, s)))
        print("   training flow:")
        w, nt, s, _ = run_flow(it, it.dim, n, args.seed, epochs=epochs)
        results.append(dict(integrand=it.name, reference=it.reference, **summarize("flow", w, it.reference, nt, s)))
        # momentum-space tropical sampling and its sector hybrid, given a sampling graph:
        # the integrand's own graph for scalar integrals, bubble propagators^1.25 for the bubble
        graph = it.meta["graph"]() if "graph" in it.meta else bubble_sampling_graph()
        mt = MomentumTropical(graph, it.momentum_integrand)
        t0 = time.time()
        w = mt.weights(n, seed=args.seed)
        results.append(dict(integrand=it.name, reference=it.reference,
                            **summarize("momtrop", w, it.reference, 0, time.time() - t0)))
        print("   training momentum sector hybrid:")
        t0 = time.time()
        model = train_sector_hybrid(table=MomentumSectorTable(mt), epochs=epochs, seed=args.seed)
        w = sector_hybrid_weights(model, n, seed=args.seed + 1)
        results.append(dict(integrand=it.name, reference=it.reference,
                            **summarize("mom-sector", w, it.reference, epochs * 4096, time.time() - t0)))
        print("   training full hybrid:")
        t0 = time.time()
        model = train_full_hybrid(mt, epochs=epochs, seed=args.seed)
        w = full_hybrid_weights(model, n, seed=args.seed + 1)
        results.append(dict(integrand=it.name, reference=it.reference,
                            **summarize("full-hyb", w, it.reference, epochs * 4096, time.time() - t0)))
        for r in results[-6:]:
            print(f"   {r['method']:10s} {r['estimate']:+.6f} +- {r['error']:.1e}  pull {r['pull']:+5.2f}  "
                  f"rel sd/sample {r['rel_sd_per_sample']:8.3f}  unw.eff {r['unweighting_eff']:.4f}  {r['seconds']:6.1f}s")

    # Feynman-parameter space: all four samplers integrate the same function
    param_results = []
    for name, g, ref in I.parametric_problems():
        print(f"\n== {name} (Feynman-parameter space, dim {g.n - 1})\n   reference = {ref:.10f}")
        f, d = g.simplex_integrand, g.n - 1
        w, nt, s = run_plain(f, d, n, args.seed)
        param_results.append(dict(integrand=name, reference=ref, **summarize("plain MC", w, ref, nt, s)))
        w, nt, s = run_vegas(f, d, n, args.seed, train_iters=vegas_iters)
        param_results.append(dict(integrand=name, reference=ref, **summarize("VEGAS", w, ref, nt, s)))
        print("   training flow:")
        w, nt, s, _ = run_flow(f, d, n, args.seed, epochs=epochs)
        param_results.append(dict(integrand=name, reference=ref, **summarize("flow", w, ref, nt, s)))
        t0 = time.time()
        ts = TropicalSampler(g)
        w = ts.weights(n, seed=args.seed)
        param_results.append(dict(integrand=name, reference=ref, **summarize("tropical", w, ref, 0, time.time() - t0)))
        # hybrids: VEGAS / flow on the tropical pull-back h(u) = f/p_trop at from_cube(u)
        h = ts.pulled_back_integrand
        w, nt, s = run_vegas(h, d, n, args.seed, train_iters=vegas_iters)
        param_results.append(dict(integrand=name, reference=ref, **summarize("trop+VEGAS", w, ref, nt, s)))
        print("   training tropical+flow:")
        w, nt, s, _ = run_flow(h, d, n, args.seed, epochs=epochs)
        param_results.append(dict(integrand=name, reference=ref, **summarize("trop+flow", w, ref, nt, s)))
        print("   training sector hybrid:")
        t0 = time.time()
        model = train_sector_hybrid(ts, epochs=epochs, seed=args.seed)
        w = sector_hybrid_weights(model, n, seed=args.seed + 1)
        param_results.append(dict(integrand=name, reference=ref,
                                  **summarize("sector-hyb", w, ref, epochs * 4096, time.time() - t0)))
        for r in param_results[-7:]:
            print(f"   {r['method']:10s} {r['estimate']:+.6f} +- {r['error']:.1e}  pull {r['pull']:+5.2f}  "
                  f"rel sd/sample {r['rel_sd_per_sample']:8.3f}  unw.eff {r['unweighting_eff']:.4f}  {r['seconds']:6.1f}s")

    # momentum space with a sampling graph that does not match the integrand
    by_name = {it.name: it for it in I.all_integrands()}
    mismatched = []
    for graph_name, int_name in [("kite_massless", "kite_m1"), ("triangle_massless", "triangle_m1")]:
        it = by_name[int_name]
        label = f"{int_name}, {graph_name.split('_')[0]} graph without masses"
        print(f"\n== {label}")
        mt = MomentumTropical(by_name[graph_name].meta["graph"](), it.momentum_integrand)
        row = dict(case=label, integrand=int_name)
        w = mt.weights(n, seed=args.seed)
        row["momtrop"] = summarize("momtrop", w, it.reference, 0, 0)
        model = train_sector_hybrid(table=MomentumSectorTable(mt), epochs=epochs, seed=args.seed, log_every=0)
        row["mom-sector"] = summarize("mom-sector", sector_hybrid_weights(model, n, seed=args.seed + 1), it.reference, 0, 0)
        model = train_full_hybrid(mt, epochs=epochs, seed=args.seed, log_every=0)
        row["full-hyb"] = summarize("full-hyb", full_hybrid_weights(model, n, seed=args.seed + 1), it.reference, 0, 0)
        for m in ["momtrop", "mom-sector", "full-hyb"]:
            r = row[m]
            print(f"   {m:10s} {r['estimate']:+.6f} +- {r['error']:.1e}  pull {r['pull']:+5.2f}  rel sd/sample {r['rel_sd_per_sample']:8.3f}")
        mismatched.append(row)
    if not args.quick:
        with open("results_mismatched.json", "w") as fh:
            json.dump(mismatched, fh, indent=2)

    out = "results_quick.json" if args.quick else "results.json"
    with open(out, "w") as fh:
        json.dump(dict(n_eval=n, uv_scaling=scaling, momentum_space=results,
                       feynman_parameter_space=param_results), fh, indent=2)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
