"""Tropical sampling in loop-momentum space (Euclidean), for black-box integrands.

Goal: integrate an arbitrary momentum-space integrand g(k), given as a black
box (it may contain numerators and local counterterms), using a "sampling
graph" with propagators D_e(k) = p_e(k)^2 + m_e^2 and powers nu_e that mimics
its singular and UV structure.

Construction (derived here; it is in the spirit of momtrop, Borinsky et al.,
but not checked against that paper):

  1. a ~ p_trop(a)                      tropical sampler, chart max(a) = 1
  2. r ~ Gamma(shape w, rate F(a)/U(a)) w = sum nu_e - L D/2
  3. lam = r a
  4. k ~ N(k | lam) ∝ exp(-sum_e lam_e D_e(k))   a Gaussian in the loop momenta

Using the Schwinger identity D^-nu = int dlam lam^(nu-1) e^(-lam D)/Gamma(nu),
one checks that the estimator

  w = N(k) * f(a) / p_trop(a),    N(k) = g(k) * prod_e D_e(k)^nu_e,

is unbiased for int d^(DL)k / pi^(DL/2) g(k): the radial integral and the
Gaussian normalisation cancel exactly, leaving the parametric tropical weight
times the "numerator" N(k). For g equal to the sampling graph's own integrand,
N = 1 and the variance equals that of parametric tropical sampling, now with
momentum-space samples. Requirements: D_e > 0 (Euclidean), w > 0 and
convergent tropical sectors; for finite variance N(k) must stay bounded where
the sampling density is small, i.e. the sampling graph must fall off no faster
than g at large k and be no more singular than g where g is singular.

Minkowski integrands: after the energy integration (ltd.py) the integrand
depends on on-shell energies E_e = sqrt(q_e^2 + m_e^2), which are not quadratic
in k. The construction still applies to the remaining spatial integral: use a
D = 3 sampling graph whose propagators are E_e^2 (see ltd.py).
"""

import numpy as np

from tropical import ParametricIntegral, TropicalSampler


class MomentumTropical:
    def __init__(self, graph: ParametricIntegral, g_momentum):
        """g_momentum: (N, D L) -> (N,), integrand for the measure d^(DL)k / pi^(DL/2)."""
        self.graph, self.g = graph, g_momentum
        self.ts = TropicalSampler(graph)

    def numerator(self, a, rng):
        """Draw k given a (steps 2-4) and return N(k) = g(k) prod D_e(k)^nu_e."""
        U, F = self.graph.U_F(a)
        r = rng.gamma(self.graph.w, U / F)
        k = self.graph.sample_momenta(r[:, None] * a, rng)
        De = self.graph.propagators(k)
        return self.g(k.reshape(len(a), -1)) * np.exp(np.log(De) @ self.graph.nu)

    def weights(self, N, seed=0, chunk=200_000):
        rng = np.random.default_rng(seed)
        out = []
        for i in range(0, N, chunk):
            a = self.ts.sample(min(chunk, N - i), rng)
            out.append(self.numerator(a, rng) * self.graph.f(a) * self.ts.I_trop / self.graph.f_trop(a))
        return np.concatenate(out)


def bubble_sampling_graph(m=1.0, P=2.0, nu=1.25):
    """Bubble propagators with powers nu > 1, so that w = 2 nu - 2 > 0 and the
    sampling density falls off like |k|^(-4 nu), as slowly as the UV-subtracted
    bubble (|k|^-5) for nu = 1.25."""
    p = np.array([P, 0.0, 0.0, 0.0])
    return ParametricIntegral([[1], [1]], [np.zeros(4), p], m, nu)
