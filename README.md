# Tropical and neural importance sampling for loop integrals

A framework for benchmarking Monte Carlo samplers on locally finite loop integrands. It is tested on one- and two-loop toy integrals with known results.

| File | What it does |
|---|---|
| `integrands.py` | Integrands as black-box functions on the unit cube, plus reference values |
| `flow.py` | Normalizing-flow sampler (piecewise-linear couplings), trained to minimise Var(f/q) |
| `tropical.py` | Tropical Monte Carlo in Feynman-parameter space (Borinsky, arXiv:2008.12310), any loop number |
| `benchmark.py` | Compares plain MC, VEGAS, the flow, tropical sampling and two tropical hybrids on equal sample budgets; includes a UV scaling check |
| `validate_two_loop.py` | Checks the tropical sampler and computes the massive-kite reference |

Setup (tested with Python 3.14):

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

```bash
.venv/bin/python benchmark.py          # full run, writes results.json (~3 min on an M2)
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

## Results

Run: 400k evaluation samples per method, seed 0. The flow was trained on 1.2M calls to the integrand; VEGAS adapted on 15 × 40k calls; tropical sampling needs no training.

All tables give the relative standard deviation per sample, sd(w)/|I|; lower is better.

**Feynman-parameter space.** All six samplers integrate the same function.

| Integrand (dims) | Plain MC | VEGAS | Flow | Tropical | trop+VEGAS | trop+flow |
|---|---|---|---|---|---|---|
| triangle_m1 (2D) | 0.59 | 0.075 | **0.034** | 0.93 | 0.17 | 0.32 |
| triangle_m0.1_peaked (2D) | 1.08 | 0.26 | **0.067** | 2.14 | 0.29 | 0.72 |
| triangle_massless (2D) | 1.48 | 0.33 | **0.12** | 0.63 | 0.17 | 0.18 |
| kite_massless (4D) | 10.9 | 0.97 | 0.49 | 0.68 | 0.36 | **0.35** |
| kite_m1 (4D) | 8.8 | 0.78 | **0.19** | 1.08 | 0.35 | 0.59 |

Unweighting efficiency on the massless kite: flow 0.65%, tropical 18%, trop+VEGAS 18%, trop+flow 23%.

**Momentum space.** Tropical sampling does not apply here; momentum-space tropical sampling is not implemented yet.

| Integrand (dims) | Plain MC | VEGAS | Flow | Pull of the flow estimate |
|---|---|---|---|---|
| bubble_uv_sub (4D) | 17.1 | 9.6 | **4.6** | +1.4 |
| triangle_m1 (4D) | 1.67 | 1.12 | **0.43** | +0.2 |
| triangle_m0.1_peaked (4D) | 3.15 | 1.23 | **0.63** | −0.2 |
| triangle_massless (4D) | 3.16 | 1.28 | **0.68** | −0.5 |
| kite_massless (8D) | 26.5 | 5.2 | **4.6** | −1.2 |
| kite_m1 (8D) | 4.6 | 3.5 | **2.4** | −0.2 |

## What the two-loop runs show

1. **On the massless kite, the hybrids beat every other method.**
   - trop+flow needs 2.0× fewer samples than the plain flow, 3.9× fewer than tropical alone and 7.8× fewer than VEGAS.
   - Its unweighting efficiency is 23%, against 0.65% for the plain flow.
   - trop+VEGAS gets almost the same variance in 0.4 s, with no neural network.

   This is the case that matters for the proposal: power-law UV/IR structure, which tropical sampling captures and which the plain flow struggles to learn.
2. **On massive integrals, the plain flow is still best,** and trop+flow does worse than trop+VEGAS.
   - Longer training barely helps: on the massive kite, 900 epochs with 64 bins gives 0.47, against 0.18 for the plain flow.
   - The likely cause is the map: it is discontinuous at sector boundaries, so h is piecewise smooth with jumps that the flow's couplings model poorly. VEGAS's axis-aligned grid copes better.
   - Fix to try: make the sector an explicit channel (one flow per sector, or a flow conditioned on the sector), as in multichannel MadNIS.
3. **Mass scales are invisible to tropical sampling alone.** The hybrids recover most of that loss (massive kite: 1.08 → 0.35 with trop+VEGAS).
4. **In momentum space the two-loop integrals are hard for every method.**
   - VEGAS's error bars are unreliable in 8D: its massive-kite estimate is 4.3σ low, and its massless-kite estimate 3.7σ low.
   - All methods come out low on the massless kite, a sign of heavy-tailed weights.
   - The flow is the only method with consistent pulls.
   - In momentum space the flow's gain over VEGAS shrinks with dimension: 3.5–7× in samples at one loop, 1.3–2.2× at two loops.
5. **Overall:** a tropical base distribution plus an adaptive correction is the best sampler on the integral with the most realistic singular structure. This supports building the momentum-space version (tropical base in momentum space + correction), since the real LTD integrands of the proposal only exist there.

**Caveats.**
- VEGAS samples i.i.d. from its frozen adapted grid, without stratification, so it is compared with the flow on the same footing. Production VEGAS would do better; it is used that way for the massive-kite reference.
- VEGAS's adaptation is not seeded through numpy, so its numbers vary by about ±30% between runs.
- With heavy-tailed weights a single 400k-sample run can give a misleading standard deviation. The momentum-space massless numbers should be read as lower bounds on the true spread.
- The flow costs 10–20 s of training. That is irrelevant for an expensive two-loop integrand, but VEGAS and tropical sampling win in wall-clock time on these cheap toys.

## Next steps

1. **Sector-aware hybrid flow:** a multichannel flow with one channel per tropical sector, or a flow conditioned on the sector, to remove the jumps in h. If it beats the plain flow on massive integrals too, the hybrid wins everywhere.
2. **Momentum-space tropical sampling** (momtrop-style) as the base distribution for LTD integrands, with the same correction layer on top.
3. **Literature check before claiming novelty.** Search for prior work combining tropical sampling with normalizing flows or VEGAS; none was checked here.
4. **Minkowski / LTD integrands** after the energy integration, then a real-virtual piece.
5. **Stretch goal:** a learned contour deformation for kinematics above threshold.
