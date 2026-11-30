# Tropical and neural importance sampling for loop integrals

A framework for benchmarking Monte Carlo samplers on locally finite loop integrands. It is tested on one- and two-loop toy integrals with known results, with Euclidean kinematics and with Minkowski kinematics below and above threshold.

| File | What it does |
|---|---|
| `integrands.py` | Integrands as black-box functions on the unit cube, plus reference values |
| `flow.py` | Normalizing-flow sampler (piecewise-linear couplings), trained to minimise Var(f/q) |
| `tropical.py` | Tropical Monte Carlo in Feynman-parameter space (Borinsky, arXiv:2008.12310), any loop number |
| `sector_flow.py` | Sector-aware hybrid: tropical sectors as explicit channels plus a sector-conditioned flow (parametric and momentum space) |
| `momtrop.py` | Tropical sampling in loop-momentum space for black-box integrands (Euclidean) |
| `momentum_flow.py` | Full hybrid: learnable sector, ratios, Schwinger scale and loop momenta |
| `ltd.py` | Minkowski integrands after the loop-energy integrals (time-ordered form of LTD), 3L-dimensional, with a contour deformation above threshold |
| `validate_ltd.py` | Checks the Minkowski integrands against Feynman-parameter results (below and above threshold) and computes the two-loop references |
| `validate_momtrop.py` | Checks the momentum-space sampler, including integrands that differ from the sampling graph |
| `benchmark.py` | Compares all samplers on equal sample budgets, in Feynman-parameter and momentum space; includes a UV scaling check |
| `validate_two_loop.py` | Checks the tropical sampler and computes the massive-kite reference |
| `make_tables.py` | Writes the README result tables from `results.json` |

Setup (tested with Python 3.14):

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

```bash
.venv/bin/python benchmark.py          # full run, writes results.json (~20 min on an M2)
.venv/bin/python benchmark.py --quick  # smoke test
.venv/bin/python validate_two_loop.py  # ~20 s
.venv/bin/python validate_ltd.py       # ~7 min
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

## Momentum-space tropical sampling (`momtrop.py`)

This samples loop momenta directly and evaluates a momentum-space integrand g(k) as a black box, so it can handle numerators and local counterterms. The user supplies a *sampling graph*: propagators D_e(k) with powers ν_e that mimic g's structure. The steps:

1. **Feynman parameters:** a ~ p_trop, from the tropical sampler.
2. **Scale:** r ~ Gamma(shape ω, rate F(a)/U(a)), with ω = Σν_e − LD/2 (D = 4 here, D = 3 for the Minkowski integrands below).
3. **Loop momenta:** k ~ exp(−Σ_e r a_e D_e(k)), a Gaussian.

By the Schwinger identity, the weight

w = N(k) · f(a)/p_trop(a),   N(k) = g(k) · Π_e D_e(k)^ν_e,

is unbiased for ∫ d^(DL)k/π^(DL/2) g(k). The radial integral and the Gaussian normalisation cancel exactly, leaving the parametric tropical weight times the "numerator" N(k).

This construction was derived here, in the spirit of momtrop (Borinsky et al.); it has not been compared with that paper. It needs D_e > 0. For Minkowski integrands it is applied to the spatial integral left after the energy integrals; see the next section.

**Important:** when g is exactly the sampling graph's own integrand, N(k) = 1 and the weights equal the Feynman-parameter weights. The momentum samples then come for free, but nothing about the momentum step is tested. Only cases where g differs from the sampling graph test it.

**Checks (`validate_momtrop.py`, 6 seeds × 2M samples pooled):**
- Massive kite sampled with the massless kite graph: +0.4σ.
- UV-subtracted bubble (signed, with a counterterm) sampled with bubble propagators to the power 1.25: −0.5σ.
- Massive triangle sampled with the massless triangle graph: −0.7σ.

**Momentum sector hybrid.** The sector hybrid with the same momentum step added. The flow learns over (sector, ratios); the k-step is fixed, so the flow can only learn N(k) averaged over k.

### Full hybrid (`momentum_flow.py`)

A second flow makes the Schwinger scale and the loop momenta learnable too. Given the sector and ratios, it draws (u_r, u_k) ∈ [0,1]^(1+DL), and then:
- **Scale:** r = Gamma⁻¹(u_r; ω) · U/F, the inverse CDF of the tropical radial law.
- **Loop momenta:** k = k0(ra) + chol(ra) · Φ⁻¹(u_k), the inverse CDF of the Gaussian.

The second flow is conditioned on the sector (permutation matrix) and the ratios. Uniform (u_r, u_k) reproduces the fixed steps exactly, so the weight is the momentum-tropical weight divided by the two flow densities and the sector-probability ratio. Untrained, it reproduces momentum tropical sampling (same spread on the bubble and both mismatched cases). All parts are trained jointly on Var(w), still without differentiating g.

## Minkowski kinematics (`ltd.py`)

For Minkowski external momenta the loop-energy integrals are done analytically, leaving a 3L-dimensional integral over the loop three-momenta. `ltd.py` uses the time-ordered form of that result: with on-shell energies E_e = √(|q_e|² + m_e²),

I = (2/π)^L ∫ Π_l d³k_l · Π_e 1/(2E_e) · Σ_orderings Π_(j=1)^(V−1) 1/(C_j + P_j).

- The sum runs over the V! time orderings of the vertices.
- C_j is the sum of E_e over the edges crossing the j-th cut of the ordering.
- P_j is the external energy entering the vertices before that cut.

This is what the loop-tree-duality (LTD) energy integrals give, written so that there are no spurious (dual) singularities and no cancellations between terms. It was derived here from the time representation of the propagators, and is checked numerically below. The sign convention is that of `integrands.py`: with all external energies zero it is the Euclidean integral.

**Below threshold**, in every channel s < (Σ cut masses)², so every C_j + P_j > 0 for all k. The integrand is then smooth and positive, but it is not a product of quadratic propagators. `LTDGraph` detects channels above threshold and refuses them unless a contour deformation is set (next section).

**Sampling.** Momentum tropical sampling runs unchanged on a D = 3 Euclidean *sampling graph* with propagators E_e² = |q_e|² + m_e². The powers default to ν_e = (2n−L)/(2n), which match the large-|k| fall-off. Even with the right masses, N(k) = g(k) Π E_e^(2ν_e) is now a non-trivial bounded function. So unlike the Euclidean scalar integrals, this is a real test of the learnable momentum stage.

**Checks (`validate_ltd.py`, 2M samples, 8M for the kites):**
- Euclidean region (zero external energies): reproduces the 4D massive triangle (−0.2σ) and massive kite (−0.9σ) from 3- and 6-dimensional integrals.
- Minkowski triangles: agree with 2D quadrature of the Feynman-parameter form (−0.4σ, +0.3σ).
- Minkowski kites: the references come from VEGAS in Feynman parameters, using the Minkowski metric (p² = 2: 1.146814 ± 0.000028; p² = 3.84: 2.750337 ± 0.000091). Momentum-space sampling agrees with them (+0.3σ, +0.9σ).

### Above threshold: contour deformation

Above threshold some C_S + P_S vanish on surfaces in loop-momentum space (ellipsoids at one loop), and the Feynman prescription says how to pass them: E_e → E_e − i0. The integral is moved onto a complex contour K → K + iκ(K), K ∈ ℝ^(3L), and integrated over real K with the Jacobian included. The integrand is then complex but bounded.

- **Deformation field:** κ = −λ h(r) (K − K\*), with h = (1 + r²/R²)^(−1/2) and r = |K − K\*|. Its Jacobian is (1 − iλh)^(3L−1) (1 − iλh³).
- **Source point K\*:** chosen inside every threshold region {C_S + P_S ≤ 0}, by minimising max_S (C_S + P_S).
- **Why the sign is right:** each C_S is a sum of convex E_e, so each region is convex. On its boundary, K − K\* points outwards, so Im(C_S + P_S) < 0 on every threshold surface: the −i0.
- **Staying on the principal branch:** |κ| ≤ λR, so with λR = 0.8 below the masses (all 1), Re(q_e²) + m_e² stays positive. Each E_e then stays on its principal branch.
- **Limitation:** this single-source deformation needs the threshold regions to share a point. `find_source` checks this and refuses otherwise. Disjoint regions need several sources with a partition of unity, and that is not implemented.

λ = 0.8 and R = 1 are fixed by hand. Larger λ smooths the ridge more (relative spread per sample on the kite: 3.96, 2.84, 2.41 at λ = 0.4, 0.6, 0.8).

**Checks (`validate_ltd.py`, section 4):**
- **Independent reference:** the same integrals in Feynman parameters, with the standard deformation x_j → x_j − iλ x_j(1 − x_j) ∂F/∂x_j.
  - The triangles' results agree to 7 digits for λ = 0.3 and 1.
  - The kite (VEGAS, 4D) agrees within errors for λ = 0.3 and 0.8. The value used as the reference is 0.08187(26) + 2.52130(30)i at p² = 6. VEGAS is unseeded, so a rerun gives a slightly different number; the last one was 0.08216(26) + 2.52097(30)i, within about 1σ.
- **Momentum-space agreement:** the momentum-space integrals, with their own deformation, agree with these references at λ = 0.5 and λ = 0.8. All real and imaginary pulls are within 1.4σ (2M samples per triangle, 16M for the kite).
- **Deformation conditions:** at sampled points near a threshold surface, max Im(C + P) is negative (−0.06 to −0.57). The smallest Re(q²) + m² seen is 0.85, well clear of the branch cut.

## Results

Run: 400k evaluation samples per method, seed 0. The tables below are generated from `results.json` by `make_tables.py`. The flow was trained on 1.2M calls to the integrand; VEGAS adapted on 15 × 40k calls; tropical sampling needs no training.

All tables give the relative standard deviation per sample, sd(w)/|I|; lower is better.

**Feynman-parameter space.** All seven samplers integrate the same function.

<!-- BEGIN:param-table -->
| Integrand (dims) | Plain MC | VEGAS | Flow | Tropical | trop+VEGAS | trop+flow | Sector hybrid |
|---|---|---|---|---|---|---|---|
| triangle_m1 (2D) | 0.591 | 0.0748 | **0.0341** | 0.932 | 0.173 | 0.323 | 0.0539 |
| triangle_m0.1_peaked (2D) | 1.08 | 0.256 | **0.0671** | 2.14 | 0.279 | 0.712 | 0.146 |
| triangle_massless (2D) | 1.48 | 0.33 | 0.119 | 0.632 | 0.165 | 0.178 | **0.0317** |
| kite_massless (4D) | 10.9 | 0.955 | 0.493 | 0.684 | 0.361 | 0.346 | **0.0599** |
| kite_m1 (4D) | 8.82 | 0.776 | 0.186 | 1.08 | 0.347 | 0.588 | **0.0888** |
<!-- END:param-table -->

<!-- BEGIN:param-unweighting -->
Unweighting efficiency on the kites (massless / massive): flow 0.65% / 3.4%, tropical 18% / 5.6%, sector hybrid 60% / 37%.
<!-- END:param-unweighting -->

**Momentum space.** Momentum tropical and the momentum sector hybrid use each integral's own propagators as the sampling graph (bubble: its propagators to the power 1.25). So for the triangles and kites N(k) = 1, and their numbers equal the parametric tropical and sector-hybrid numbers above. Only the bubble row tests the momentum step.

<!-- BEGIN:mom-table -->
| Integrand (dims) | Plain MC | VEGAS | Flow | Momentum tropical | Momentum sector hybrid | Full hybrid | Pull, VEGAS | Pull, Flow |
|---|---|---|---|---|---|---|---|---|
| bubble_uv_sub (4D) | 17.1 | 9.65 | 4.59 | 5.47 | 4.42 | **3.52** | −1.3 | +1.4 |
| triangle_m1 (4D) | 1.67 | 1.18 | 0.431 | 0.933 | **0.0539** | 0.057 | −1.5 | +0.2 |
| triangle_m0.1_peaked (4D) | 3.15 | 1.2 | 0.632 | 2.2 | **0.146** | 0.148 | −1.2 | −0.2 |
| triangle_massless (4D) | 3.16 | 1.34 | 0.684 | 0.634 | **0.0317** | 0.0341 | −0.8 | −0.5 |
| kite_massless (8D) | 26.5 | 6.49 | 4.64 | 0.683 | **0.0599** | 0.0625 | −2.4 | −1.2 |
| kite_m1 (8D) | 4.56 | 3.18 | 2.36 | 1.08 | **0.0888** | 0.0906 | −4.7 | −0.2 |
<!-- END:mom-table -->

**Minkowski kinematics below threshold** (`ltd.py`). Plain MC, VEGAS and the flow integrate the 3L-dimensional integrand on the cube. The tropical methods use the D = 3 sampling graph with the integrand's masses. All internal masses are 1; the "near" cases sit just below the two-particle threshold s = 4.

<!-- BEGIN:ltd-table -->
| Integrand (dims) | Plain MC | VEGAS | Flow | Momentum tropical | Momentum sector hybrid | Full hybrid | Pull, Flow | Pull, Full hybrid |
|---|---|---|---|---|---|---|---|---|
| triangle_mink (3D) | 1.47 | 0.805 | 0.258 | 0.71 | 0.192 | **0.0636** | −0.9 | −0.4 |
| triangle_mink_near (3D) | 4.72 | 0.956 | 0.298 | 2.08 | 1.65 | **0.216** | −0.6 | −0.2 |
| kite_mink (6D) | 2.93 | 2.23 | 1.13 | 0.893 | 0.362 | **0.137** | −0.9 | −0.5 |
| kite_mink_near (6D) | 7.32 | 2.05 | 1.3 | 2.82 | 2.16 | **0.537** | −1.6 | −0.4 |
<!-- END:ltd-table -->

**Minkowski kinematics above threshold** (deformed contour, λ = 0.8). The integrands are complex. The spread is √(E|w − I|²)/|I|, and the real and imaginary parts get separate pulls. VEGAS adapts on |f|, and the flows minimise E|w|², so they learn a density proportional to |f|. The sampling graph is the same as below threshold: it knows nothing about the threshold surfaces.

<!-- BEGIN:above-table -->
| Integrand (dims) | Plain MC | VEGAS | Flow | Momentum tropical | Momentum sector hybrid | Full hybrid | Pulls (re, im), Flow | Pulls (re, im), Full hybrid |
|---|---|---|---|---|---|---|---|---|
| triangle_above (3D) | 2.54 | 0.836 | 0.365 | 1.17 | 0.807 | **0.268** | −1.9, −0.2i | −0.6, +0.2i |
| triangle_above2 (3D) | 3.25 | 1.6 | 1.21 | 1.81 | 1.42 | **1.15** | −1.6, −0.1i | +0.7, +1.5i |
| kite_above (6D) | 5.91 | 2.69 | 2.95 | 2.4 | 1.86 | **1.12** | +0.5, +1.0i | +0.1, +0.3i |
<!-- END:above-table -->

**Mismatched sampling graphs** (from `results_mismatched.json`; 400k samples; VEGAS and plain flow from `results.json`):

<!-- BEGIN:mismatch-table -->
| Integrand, sampling graph | VEGAS | Flow | Momentum tropical | Momentum sector hybrid | Full hybrid | Pull, full hybrid |
|---|---|---|---|---|---|---|
| kite_m1 (8D), kite graph without masses | 3.18 | 2.36 | 2.3 | 1.86 | **0.404** | −0.4 |
| triangle_m1 (4D), triangle graph without masses | 1.18 | 0.431 | 1.02 | 0.852 | **0.201** | +0.9 |
<!-- END:mismatch-table -->

## What the runs show

1. **The sector-aware hybrid is the best sampler on both two-loop integrals.**
   - Massless kite: 67× fewer samples than the plain flow and roughly 250× fewer than VEGAS for the same precision.
   - Massive kite: 4.4× fewer samples than the plain flow.
   - Its unweighting efficiency is 60% and 37%, against 0.65% and 3.4% for the plain flow.
   - Training costs the same as the plain flow (about 13 s).
2. **Keeping the sector discrete was the fix.** The plain hybrid (trop+flow), whose map jumps at sector boundaries, reached only 0.35 and 0.59 on the kites. This supports the diagnosis that the jumps, not too little training, held it back.
3. **The plain flow still wins on the massive one-loop triangles** (2D): 0.034 vs 0.054, and 0.067 vs 0.146. There the tropical base adds little, and splitting the space into sectors costs some flexibility. The hybrid's advantage grows with loop number and with power-law (UV/IR-type) structure: the case relevant for the proposal.
4. **Tropical sampling alone cannot see mass scales;** every hybrid recovers that (massive kite: 1.08 → 0.089 with the sector hybrid).
5. **In momentum space, plain MC, VEGAS and the plain flow struggle on the two-loop integrals.**
   - All three come out low on the massless kite, a sign of heavy-tailed weights.
<!-- BEGIN:mom-vegas -->
   - VEGAS's error bars are unreliable in 8D: in this run its kite estimates are 4.7σ (massive) and 2.4σ (massless) low. The size changes from run to run (between 1.8σ and 7σ in the runs so far), since its adaptation is not seeded.
   - In momentum space the flow's gain over VEGAS shrinks with dimension: 3.6–7.4× in samples at one loop, 1.8–2.0× at two loops.
<!-- END:mom-vegas -->
6. **Momentum-space tropical sampling fixes this when the sampling graph matches the integrand.**
   - With N(k) = 1 it inherits the parametric results: on the massless kite the momentum sector hybrid needs about 6000× fewer samples than the plain momentum-space flow.
   - That is the best case: the sampler knows the integrand's propagators exactly.
7. **With the momentum stage fixed, most of that gain disappears when the graph doesn't match** (momentum sector hybrid). This is the realistic case: real integrands with numerators and counterterms always have N(k) ≠ 1. The flow only learns over (sector, ratios), so it cannot learn how N(k) depends on k.
8. **Making the momentum stage learnable (full hybrid) recovers most of it.**
   - Massive kite with the massless sampling graph: 34× fewer samples than the plain flow and 21× fewer than the momentum sector hybrid.
   - Massive triangle with the massless sampling graph: 4.6× fewer than the plain flow, where the momentum sector hybrid had been 3.9× worse.
   - UV-subtracted bubble (signed, with a counterterm): 1.7× fewer than the plain flow, and 16% unweighting efficiency against 0.86%.
   - Where the graph matches, the full hybrid is within about 5% of the momentum sector hybrid (slightly worse in every case), so the extra flow costs little.
   - It costs about 2× the plain flow's training time (40 s vs 20 s on the kites).

   The full hybrid is the best sampler on the three momentum-space cases where the sampling graph differs from the integrand, and close to the best everywhere else. The bubble gain is the smallest. Its counterterm makes N(k) change sign, which no positive density can follow; splitting the integrand into positive and negative parts, each with its own channel, is the standard fix to try.

9. **Minkowski kinematics below threshold: the full hybrid is the best sampler on all four cases.** Here N(k) ≠ 1 even with the right masses, because the energy-integrated integrand is not a product of propagators.
<!-- BEGIN:ltd-findings -->
   - Fewer samples than the plain flow for the same precision: triangle_mink 16.5×, triangle_mink_near 1.9×, kite_mink 68.0×, kite_mink_near 5.9×.
   - Fewer than momentum tropical sampling with the fixed momentum step: triangle_mink 124×, triangle_mink_near 93×, kite_mink 42×, kite_mink_near 28×.
   - Unweighting efficiency of the full hybrid: 61%, 18%, 29%, 4.8% (plain flow: 7.8%, 8.9%, 0.45%, 0.87%).
   - Largest pull among the flow and tropical methods in this run: +2.5σ (momentum sector hybrid, triangle_mink); the full hybrid's pulls are all within 0.5σ.
<!-- END:ltd-findings -->
   - Near threshold the integrand develops a sharp ridge where C + P is small. All samplers lose there, and the tropical base without the learnable momentum stage is worse than the plain flow. The ridge is in momentum space, not in the Feynman parameters, so only the momentum stage can learn it.

10. **Above threshold, with a contour deformation, the full hybrid is again the best sampler.**
<!-- BEGIN:above-findings -->
   - Fewer samples than the plain flow: triangle_above 1.9×, triangle_above2 1.1×, kite_above 6.9×.
   - Fewer than momentum tropical sampling: triangle_above 19.2×, triangle_above2 2.5×, kite_above 4.6×.
   - Fewer than the momentum sector hybrid: triangle_above 9.1×, triangle_above2 1.5×, kite_above 2.8×.
   - Largest pull of any method in this run: +3.6σ (momentum sector hybrid, triangle_above, real part).
<!-- END:above-findings -->
   - The deformed integrand has a ridge along each threshold surface, smoothed by the deformation. As near threshold, only the learnable momentum stage can follow it.
   - Above threshold the gains are smaller than below. The two-channel triangle is close to a tie with the plain flow. The deformation strength was not tuned per case, and it sets how sharp the ridge is.
   - **Open issue:** the momentum sector hybrid tends to come out high on the Minkowski triangles. A recheck with 5 × 1M fresh samples gave pooled real-part pulls of +1.4σ (triangle_mink) and +2.4σ (triangle_above). Its fixed k-step is the same one momentum tropical sampling uses, and that agrees with the references at high statistics; so does the full hybrid. Whether this is a bias or an underestimated error from heavy-tailed weights is not yet resolved.

**Caveats.**
- VEGAS samples i.i.d. from its frozen adapted grid, without stratification, so it is compared with the flow on the same footing. Production VEGAS would do better; it is used that way for the massive-kite reference.
- VEGAS's adaptation is not seeded through numpy, so its numbers vary by about ±30% between runs.
- With heavy-tailed weights a single 400k-sample run can give a misleading standard deviation. The momentum-space massless numbers should be read as lower bounds on the true spread.
- The flow costs 10–20 s of training. That is irrelevant for an expensive two-loop integrand, but VEGAS and tropical sampling win in wall-clock time on these cheap toys.

## Next steps

1. **Signed integrands:** split g into positive and negative parts with separate channels, for the counterterm case (the bubble had the smallest gain).
2. **Towards the proposal's integrands:**
   - numerators and local UV counterterms in the Minkowski integrand (a squared propagator does not fit the time-ordered formula as written);
   - multi-source deformations for thresholds whose regions do not overlap;
   - three-particle thresholds of the kite (p² > 9).
3. **Scaling with loop number:** three-loop propagator graphs with known values. n! sectors grows fast, so the categorical may need to become sequential (autoregressive) sector choices, following the tropical recursion.
4. **Literature check before claiming novelty.** Search for prior work combining tropical sampling (parametric or momentum space) with normalizing flows or VEGAS; none was checked here.
5. **Learned deformation:** make λ, R and K\* (or a whole flow-parametrised κ) trainable, jointly with the full hybrid. The variance loss is still well defined, but the deformation conditions above have to be kept as constraints.
