"""Regenerate the result tables in README.md from results.json.

The README's numbers live between <!-- BEGIN:name --> and <!-- END:name -->
markers and are written only by this script, so they always match the
committed results.json. (VEGAS is not seeded through numpy, so its numbers
change from run to run; copying them by hand caused a mismatch once.)

Run after benchmark.py:  .venv/bin/python make_tables.py
"""

import json
import re
import sys

LABELS = {"plain MC": "Plain MC", "VEGAS": "VEGAS", "flow": "Flow", "tropical": "Tropical",
          "trop+VEGAS": "trop+VEGAS", "trop+flow": "trop+flow", "sector-hyb": "Sector hybrid",
          "momtrop": "Momentum tropical", "mom-sector": "Momentum sector hybrid"}
DIMS = {"param": {"triangle": 2, "kite": 4}, "mom": {"bubble": 4, "triangle": 4, "kite": 8}}


def fmt(x):
    return f"{x:.3g}"


def signed(x):
    return f"{x:+.1f}".replace("-", "−")


def dim(space, name):
    return next(v for k, v in DIMS[space].items() if name.startswith(k))


def grid(rows):
    names = list(dict.fromkeys(r["integrand"] for r in rows))
    methods = list(dict.fromkeys(r["method"] for r in rows))
    cell = {(r["integrand"], r["method"]): r for r in rows}
    return names, methods, cell


def sd_table(rows, space, pull_methods=()):
    names, methods, cell = grid(rows)
    head = ["Integrand (dims)"] + [LABELS[m] for m in methods] + [f"Pull, {LABELS[m]}" for m in pull_methods]
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for nm in names:
        sds = {m: cell[nm, m]["rel_sd_per_sample"] for m in methods if (nm, m) in cell}
        best = min(sds, key=sds.get)
        vals = [f"**{fmt(sds[m])}**" if m == best else fmt(sds[m]) for m in methods]
        vals += [signed(cell[nm, m]["pull"]) for m in pull_methods]
        out.append(f"| {nm} ({dim(space, nm)}D) | " + " | ".join(vals) + " |")
    return "\n".join(out)


def build(res):
    param, mom = res["feynman_parameter_space"], res["momentum_space"]
    _, _, pc = grid(param)
    _, _, mc = grid(mom)
    ue = lambda c, nm, m: f"{100 * c[nm, m]['unweighting_eff']:.2g}%"
    blocks = {
        "param-table": sd_table(param, "param"),
        "param-unweighting": "Unweighting efficiency on the kites (massless / massive): " + ", ".join(
            f"{LABELS[m].lower() if m != 'sector-hyb' else 'sector hybrid'} "
            f"{ue(pc, 'kite_massless', m)} / {ue(pc, 'kite_m1', m)}"
            for m in ["flow", "tropical", "sector-hyb"] if ("kite_m1", m) in pc) + ".",
        "mom-table": sd_table(mom, "mom", pull_methods=("VEGAS", "flow")),
    }
    gain = lambda nm: (mc[nm, "VEGAS"]["rel_sd_per_sample"] / mc[nm, "flow"]["rel_sd_per_sample"]) ** 2
    one = [gain(nm) for nm in ["bubble_uv_sub", "triangle_m1", "triangle_m0.1_peaked", "triangle_massless"]]
    two = [gain(nm) for nm in ["kite_massless", "kite_m1"]]
    blocks["mom-vegas"] = (
        f"   - VEGAS's error bars are unreliable in 8D: in this run its kite estimates are "
        f"{abs(mc['kite_m1', 'VEGAS']['pull']):.1f}σ (massive) and {abs(mc['kite_massless', 'VEGAS']['pull']):.1f}σ "
        f"(massless) {'low' if mc['kite_m1', 'VEGAS']['pull'] < 0 else 'off'}. The size changes from run to run "
        f"(between 2σ and 7σ in the runs so far), since its adaptation is not seeded.\n"
        f"   - In momentum space the flow's gain over VEGAS shrinks with dimension: "
        f"{min(one):.1f}–{max(one):.1f}× in samples at one loop, {min(two):.1f}–{max(two):.1f}× at two loops.")
    try:
        mism = json.load(open("results_mismatched.json"))
    except FileNotFoundError:
        mism = []
    rows = ["| Integrand, sampling graph | VEGAS | Flow | Momentum tropical | Momentum sector hybrid (pull) |",
            "|---|---|---|---|---|"]
    for c in mism:
        nm, graph = c["case"].split(", ", 1)
        vals = {"VEGAS": mc[nm, "VEGAS"]["rel_sd_per_sample"], "Flow": mc[nm, "flow"]["rel_sd_per_sample"],
                "trop": c["momtrop_rel_sd"], "hyb": c["mom_sector_rel_sd"]}
        best = min(vals, key=vals.get)
        cell = {k: (f"**{fmt(v)}**" if k == best else fmt(v)) for k, v in vals.items()}
        rows.append(f"| {nm} ({dim('mom', nm)}D), {graph} | {cell['VEGAS']} | {cell['Flow']} | {cell['trop']} | "
                    f"{cell['hyb']} ({signed(c['mom_sector_pull'])}) |")
    blocks["mismatch-table"] = "\n".join(rows)
    return blocks


def main():
    res = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "results.json"))
    text = open("README.md").read()
    for name, body in build(res).items():
        pat = re.compile(rf"(<!-- BEGIN:{name} -->\n).*?(\n<!-- END:{name} -->)", re.S)
        if not pat.search(text):
            raise SystemExit(f"marker {name} missing in README.md")
        text = pat.sub(lambda m: m.group(1) + body + m.group(2), text)
    open("README.md", "w").write(text)
    print("README tables regenerated from results.json")


if __name__ == "__main__":
    main()
