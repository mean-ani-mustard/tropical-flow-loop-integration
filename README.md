# Tropical and neural importance sampling for loop integrals

A framework for benchmarking Monte Carlo samplers on locally finite loop integrands. It is tested on one- and two-loop toy integrals with known results.

| File | What it does |
|---|---|
| `integrands.py` | Integrands as black-box functions on the unit cube, plus reference values |
| `flow.py` | Normalizing-flow sampler (piecewise-linear couplings), trained to minimise Var(f/q) |
| `tropical.py` | Tropical Monte Carlo in Feynman-parameter space (Borinsky, arXiv:2008.12310), any loop number |
| `sector_flow.py` | Sector-aware hybrid: tropical sectors as explicit channels plus a sector-conditioned flow |
| `benchmark.py` | Compares plain MC, VEGAS, the flow, tropical sampling and three tropical hybrids on equal sample budgets; includes a UV scaling check |
| `validate_two_loop.py` | Checks the tropical sampler and computes the massive-kite reference |
| `make_tables.py` | Writes the README result tables from `results.json` |

Setup (tested with Python 3.14):

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

```bash
.venv/bin/python benchmark.py          # full run, writes results.json (~4 min on an M2)
.venv/bin/python benchmark.py --quick  # smoke test
.venv/bin/python validate_two_loop.py  # ~20 s
```

The flow never differentiates the integrand: f is called with numpy in, numpy out. A real LTD integrand written in Rust or C++ can therefore replace the toys unchanged.

## Integrands

All use Euclidean kinematics, so everything is below threshold and no contour deformation is needed.

| Name | What it is | Dimensions (momentum / parametric) | Reference |
|---|---|---|---|
| `bubble_uv_sub` | Massive bubble minus local UV counterterm 1/(k²+μ²)²; signed | 4 / – | Exact 1D formula |
| `triangle_m1` | Massive scalar triangle, m = 1 | 4 / 2 | 2D quadrature |
| `triangle_m0.1_peaked` | Same, m = 0.1 (sharp peaks) | 4 / 2 | 2D quadrature |
| `triangle_massless` | Massless triangle, off-shell legs | 4 / 2 | 2D quadrature, rechecked to 12 digits |
| `kite_massless` | Two-loop kite (5 propagators), massless, p² = 1 | 8 / 4 | Exact: 6ζ(3) = 7.212341 |
| `kite_m1` | Two-loop kite, all masses 1, p² = 1 | 8 / 4 | 0.680861 ± 0.000018 (VEGAS, 20M samples; tropical agrees) |

**UV check.** Along a ray, |k|⁴|g| falls as 1/|k| for the subtracted bubble, so it is locally finite. Without the counterterm it tends to 1, so it diverges logarithmically.

## Tropical sampler

`tropical.py` builds the Symanzik polynomials U and F of any scalar graph from its momentum routing (U = det A, F = U·C − Bᵀ adj(A) B, computed with sympy). It then replaces each by its tropical approximation (the largest monomial, coefficients dropped). In each ordering sector of the Feynman parameters the tropical integrand is a single monomial, so it can be sampled exactly and the weight f/f^tr is bounded.

Checks (`validate_two_loop.py`):
- **Massless kite:** 10M tropical samples give 7.2118 ± 0.0016, against the exact 7.2123 (−0.3σ).
- **Massive kite:** tropical sampling agrees with high-statistics VEGAS (−0.04σ).
- **Tropical volume:** integrating f^tr directly by plain MC reproduces the volume predicted by the sector recursion (3, 6, 14, 42). The agreement is within 1σ for the massive graphs and within 1.5% for the massless ones. That plain-MC check has infinite variance in the massless cases, so its error bars there are unreliable.

## Hybrid samplers (tropical base + adaptive correction)

`TropicalSampler.from_cube(u)` is a deterministic map from the unit cube to Feynman parameters that turns uniform u into exactly the tropical density. Each sector choice is taken from a uniform variable by inverse CDF, and the leftover fraction is reused for the continuous ratio. The pulled-back integrand

h(u) = f / p_trop evaluated at from_cube(u)

has the same integral as f and is bounded wherever the tropical weight is. Any cube sampler run on h starts from tropical sampling and only has to learn the coefficient-dependent corrections f/f^tr, such as mass scales:
- **trop+VEGAS:** VEGAS on h; cheap, with no neural network.
- **trop+flow:** the flow on h. Its zero-initialised layers start at the identity, so before training it is exactly tropical sampling.

**Map check:**
- Uniform u reproduces the tropical estimates and spreads on all five graphs.
- Kolmogorov–Smirnov tests of each Feynman-parameter marginal against the direct sampler give 2.5% and 7.5% of 40 tests below p = 0.05, consistent with the 5% expected by chance.

### Sector-aware hybrid (`sector_flow.py`)

The plain hybrid's map is discontinuous at sector boundaries. The sector-aware hybrid keeps the sector discrete instead:
- **Sector:** the ordering σ of the Feynman parameters is drawn from a learnable categorical over all n! orderings, initialised to the tropical probabilities.
- **Ratios:** ρ ∈ [0,1]^(n−1) is drawn from a flow conditioned on σ (the permutation matrix is fed to every coupling network).
- **Parameters:** a_σ0 = 1 and a_σk = a_σ(k−1) · ρ_k^(1/ω_k), which is smooth inside each sector.

The weight is w = [f/p_trop](a) · P_trop(σ) / (P(σ) q_flow(ρ|σ)). Sector logits and flow are trained together on Var(w), with the same black-box gradient as the plain flow.

**Checks:**
- Untrained, it reproduces tropical sampling on all five graphs (same mean and spread).
- Trained on the kites with two seeds and 4M evaluation samples each, all four estimates agree with the references (pulls −0.3, +1.2, −1.0, +0.8).
- Weights are bounded: the largest weight is at most 3.2× the mean, and the top 100 weights carry 0.006% of the total.

## Results

Run: 400k evaluation samples per method, seed 0. The tables below are generated from `results.json` by `make_tables.py`. The flow was trained on 1.2M calls to the integrand; VEGAS adapted on 15 × 40k calls; tropical sampling needs no training.

All tables give the relative standard deviation per sample, sd(w)/|I|; lower is better.

**Feynman-parameter space.** All seven samplers integrate the same function.

<!-- BEGIN:param-table -->
| Integrand (dims) | Plain MC | VEGAS | Flow | Tropical | trop+VEGAS | trop+flow | Sector hybrid |
|---|---|---|---|---|---|---|---|
| triangle_m1 (2D) | 0.591 | 0.075 | **0.0341** | 0.932 | 0.174 | 0.323 | 0.0539 |
| triangle_m0.1_peaked (2D) | 1.08 | 0.255 | **0.0671** | 2.14 | 0.281 | 0.716 | 0.146 |
| triangle_massless (2D) | 1.48 | 0.329 | 0.119 | 0.632 | 0.165 | 0.178 | **0.0317** |
| kite_massless (4D) | 10.9 | 0.967 | 0.493 | 0.684 | 0.361 | 0.346 | **0.0599** |
| kite_m1 (4D) | 8.82 | 0.77 | 0.186 | 1.08 | 0.349 | 0.588 | **0.0888** |
<!-- END:param-table -->

<!-- BEGIN:param-unweighting -->
Unweighting efficiency on the kites (massless / massive): flow 0.65% / 3.4%, tropical 18% / 5.6%, sector hybrid 60% / 37%.
<!-- END:param-unweighting -->

**Momentum space.** Tropical sampling does not apply here; momentum-space tropical sampling is not implemented yet.

<!-- BEGIN:mom-table -->
| Integrand (dims) | Plain MC | VEGAS | Flow | Pull, VEGAS | Pull, Flow |
|---|---|---|---|---|---|
| bubble_uv_sub (4D) | 17.1 | 8.28 | **4.59** | +0.1 | +1.4 |
| triangle_m1 (4D) | 1.67 | 1.12 | **0.431** | −1.7 | +0.2 |
| triangle_m0.1_peaked (4D) | 3.15 | 1.24 | **0.632** | −1.2 | −0.2 |
| triangle_massless (4D) | 3.16 | 1.32 | **0.684** | −1.2 | −0.5 |
| kite_massless (8D) | 26.5 | 6.54 | **4.64** | −2.1 | −1.2 |
| kite_m1 (8D) | 4.56 | 2.84 | **2.36** | −6.5 | −0.2 |
<!-- END:mom-table -->

## What the runs show

1. **The sector-aware hybrid is the best sampler on both two-loop integrals.**
   - Massless kite: 67× fewer samples than the plain flow and 260× fewer than VEGAS for the same precision.
   - Massive kite: 4.4× fewer samples than the plain flow.
   - Its unweighting efficiency is 60% and 37%, against 0.65% and 3.4% for the plain flow.
   - Training costs the same as the plain flow (about 13 s).
2. **Keeping the sector discrete was the fix.** The plain hybrid (trop+flow), whose map jumps at sector boundaries, reached only 0.35 and 0.59 on the kites. This supports the diagnosis that the jumps, not too little training, held it back.
3. **The plain flow still wins on the massive one-loop triangles** (2D): 0.034 vs 0.054, and 0.067 vs 0.146. There the tropical base adds little, and splitting the space into sectors costs some flexibility. The hybrid's advantage grows with loop number and with power-law (UV/IR-type) structure: the case relevant for the proposal.
4. **Tropical sampling alone cannot see mass scales;** every hybrid recovers that (massive kite: 1.08 → 0.089 with the sector hybrid).
5. **In momentum space the two-loop integrals are hard for every method tried so far.**
   - All methods come out low on the massless kite, a sign of heavy-tailed weights.
<!-- BEGIN:mom-vegas -->
   - VEGAS's error bars are unreliable in 8D: in this run its kite estimates are 6.5σ (massive) and 2.1σ (massless) low. The size changes from run to run (between 2σ and 7σ in the runs so far), since its adaptation is not seeded.
   - In momentum space the flow's gain over VEGAS shrinks with dimension: 3.3–6.7× in samples at one loop, 1.5–2.0× at two loops.
<!-- END:mom-vegas -->

   The real LTD integrands of the proposal only exist in momentum space, so a momentum-space tropical base with the same sector-conditioned correction is the natural next step.

**Caveats.**
- VEGAS samples i.i.d. from its frozen adapted grid, without stratification, so it is compared with the flow on the same footing. Production VEGAS would do better; it is used that way for the massive-kite reference.
- VEGAS's adaptation is not seeded through numpy, so its numbers vary by about ±30% between runs.
- With heavy-tailed weights a single 400k-sample run can give a misleading standard deviation. The momentum-space massless numbers should be read as lower bounds on the true spread.
- The flow costs 10–20 s of training. That is irrelevant for an expensive two-loop integrand, but VEGAS and tropical sampling win in wall-clock time on these cheap toys.

## Next steps

1. **Momentum-space tropical sampling** (momtrop-style) as the base distribution for LTD integrands, with the sector-conditioned flow on top.
2. **Scaling with loop number:** three-loop propagator graphs with known values (for example massless ones expressible through zeta values). n! sectors grows fast, so the categorical may need to be replaced by sequential (autoregressive) sector choices, following the tropical recursion.
3. **Literature check before claiming novelty.** Search for prior work combining tropical sampling with normalizing flows or VEGAS; none was checked here.
4. **Minkowski / LTD integrands** after the energy integration, then a real-virtual piece.
5. **Stretch goal:** a learned contour deformation for kinematics above threshold.
