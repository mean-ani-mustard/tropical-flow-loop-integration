"""Toy one-loop integrands for benchmarking Monte Carlo samplers.

Every integrand is a black-box function on the unit hypercube [0,1]^4: it takes
an (N, 4) numpy array and returns an (N,) array that already includes the
Jacobian of the map to loop momentum. The samplers never need its gradient, so
a real integrand (LTD, Rust/C++ kernel, ...) can be dropped in the same way.

Conventions: Euclidean loop momentum k in R^4 and measure d^4k / pi^2, so that
    int d^4k/pi^2  1/(k^2+D)^2 - 1/(k^2+mu^2)^2  = -log(D/mu^2)
    int d^4k/pi^2  1/(k^2+D)^3                  = 1/(2D)
Euclidean kinematics keep everything below threshold: no contour deformation
is needed, which matches the core scope of the proposal.
"""

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy import integrate

DIM = 4


def cube_to_momentum(x, scale):
    """Map x in [0,1]^4 to k in R^4 with k_i = scale * tan(pi (x_i - 1/2)).

    Returns k (N,4) and the Jacobian |dk/dx| (N,).
    """
    x = np.clip(x, 1e-15, 1 - 1e-15)
    t = np.pi * (x - 0.5)
    k = scale * np.tan(t)
    jac = np.prod(scale * np.pi / np.cos(t) ** 2, axis=1)
    return k, jac


def _sq(v):
    return np.sum(v * v, axis=-1)


@dataclass
class Integrand:
    name: str
    description: str
    momentum_integrand: Callable  # g(k): (N,4) -> (N,), measure d^4k/pi^2
    reference: float
    scale: float = 1.0
    dim: int = DIM
    meta: dict = field(default_factory=dict)

    def __call__(self, x):
        k, jac = cube_to_momentum(np.asarray(x, dtype=np.float64), self.scale)
        return self.momentum_integrand(k) * jac / np.pi ** (self.dim // 2)


# --- 1. UV-subtracted massive bubble ---------------------------------------------

def bubble_uv_subtracted(m=1.0, mu=1.0, P=2.0):
    """Massive bubble minus a local UV counterterm 1/(k^2+mu^2)^2.

    Each term alone is log-divergent; the difference is finite point by point
    (|g| ~ 1/|k|^5 at large |k|). Signed integrand. Exact result:
        -int_0^1 dx log((m^2 + x(1-x) P^2) / mu^2)
    """
    p = np.array([P, 0.0, 0.0, 0.0])

    def g(k):
        return 1.0 / ((_sq(k) + m**2) * (_sq(k + p) + m**2)) - 1.0 / (_sq(k) + mu**2) ** 2

    ref, _ = integrate.quad(lambda x: -np.log((m**2 + x * (1 - x) * P**2) / mu**2), 0, 1,
                            epsabs=1e-13, epsrel=1e-13)
    return Integrand(
        name="bubble_uv_sub",
        description=f"UV-subtracted massive bubble (m={m}, mu={mu}, P^2={P**2})",
        momentum_integrand=g, reference=ref, scale=1.0,
        meta=dict(m=m, mu=mu, P=P),
    )


def bubble_unsubtracted_g(m=1.0, P=2.0):
    """The bubble without its counterterm (UV divergent). Used only for scaling checks."""
    p = np.array([P, 0.0, 0.0, 0.0])
    return lambda k: 1.0 / ((_sq(k) + m**2) * (_sq(k + p) + m**2))


# --- 2./3. massive scalar triangle ------------------------------------------------

def triangle(m=1.0, p1=(1.0, 0.0, 0.0, 0.0), p2=(0.0, 1.5, 0.0, 0.0), name=None):
    """Scalar triangle with equal internal masses, Euclidean external momenta.

    Denominators (k+q_i)^2 + m^2 with q0 = 0, q1 = p1, q2 = p1 + p2.
    Exact result via Feynman parameters: int_simplex da 1/Delta(a), with
        Delta = m^2 + sum_i a_i q_i^2 - (sum_i a_i q_i)^2.
    Small m gives sharp peaks at k = -q_i (height ~ 1/m^2).
    """
    q = np.array([np.zeros(4), np.array(p1, float), np.array(p1, float) + np.array(p2, float)])

    def g(k):
        d = [(_sq(k + qi) + m**2) for qi in q]
        return 1.0 / (d[0] * d[1] * d[2])

    def delta(a1, a2):
        a = np.array([1 - a1 - a2, a1, a2])
        s = a @ q
        return m**2 + np.sum(a * np.sum(q * q, axis=1)) - s @ s

    ref, _ = integrate.dblquad(lambda a2, a1: 1.0 / delta(a1, a2), 0, 1, 0, lambda a1: 1 - a1,
                               epsabs=1e-12, epsrel=1e-11)
    return Integrand(
        name=name or f"triangle_m{m}",
        description=f"{'massive' if m > 0 else 'massless'} scalar triangle (m={m}, Euclidean legs)",
        momentum_integrand=g, reference=ref, scale=max(m, 0.3),
        meta=dict(m=m, p1=p1, p2=p2, graph=lambda: __import__("tropical").OneLoopScalar(q, m)),
    )


# --- 4./5. two-loop kite (propagator-type master integral) -----------------------

ZETA3 = 1.2020569031595942853997
# Massive kite has no closed form. Reference from production VEGAS (adaptive,
# stratified, 20M samples) in Feynman-parameter space: 0.680861 +- 0.000018,
# agreeing with 10M tropical samples (0.680852 +- 0.00023). See validate_two_loop.py.
KITE_M1_REFERENCE = 0.680861


def kite(m=0.0, P=1.0, name=None, reference=None):
    """Two-loop kite, propagators k, k-p, l, l-p, k-l, all with mass m, p^2 = P^2.

    Massless: int d^4k d^4l / pi^4 ... = 6 zeta(3) / p^2 exactly. 8D in momentum
    space, 4D in Feynman parameters. Measure d^4k d^4l / pi^4.
    """
    p = np.array([P, 0.0, 0.0, 0.0])
    M = [[1, 0], [1, 0], [0, 1], [0, 1], [1, -1]]
    c = [np.zeros(4), -p, np.zeros(4), -p, np.zeros(4)]

    def g(kl):
        k, l = kl[:, :4], kl[:, 4:]
        den = ((_sq(k) + m**2) * (_sq(k - p) + m**2) * (_sq(l) + m**2)
               * (_sq(l - p) + m**2) * (_sq(k - l) + m**2))
        return 1.0 / den

    if reference is None:
        reference = 6 * ZETA3 / P**2 if m == 0 else KITE_M1_REFERENCE
    return Integrand(
        name=name or f"kite_m{m}",
        description=f"two-loop kite (m={m}, p^2={P**2}), 8D",
        momentum_integrand=g, reference=reference, scale=max(m, 0.5), dim=8,
        meta=dict(m=m, graph=lambda: __import__("tropical").ParametricIntegral(M, c, m)),
    )


def all_integrands():
    return [
        bubble_uv_subtracted(),
        triangle(m=1.0, name="triangle_m1"),
        triangle(m=0.1, name="triangle_m0.1_peaked"),
        triangle(m=0.0, name="triangle_massless"),
        kite(m=0.0, name="kite_massless"),
        kite(m=1.0, name="kite_m1"),
    ]


def parametric_problems():
    """The triangles and kites in Feynman-parameter space, where tropical sampling applies.

    Returns (name, ParametricIntegral, reference) triples. The bubble is left
    out: its subtracted parametric form is signed and has no tropical sampler.
    """
    return [(it.name, it.meta["graph"](), it.reference) for it in all_integrands() if "graph" in it.meta]
