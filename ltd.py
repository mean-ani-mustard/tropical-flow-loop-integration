"""Minkowski loop integrals after the loop-energy integrals: a 3L-dimensional integrand.

Start from the scalar Minkowski integral (mostly-minus metric)

    I_M = int prod_l d^4k_l/(i pi^2)  prod_e 1/(q_e^2 - m_e^2 + i0),

and do every loop-energy integral analytically. The result used here is the
time-ordered (old-fashioned perturbation theory) form, which follows from writing
each propagator as i/(q^2-m^2+i0) = (1/2E) int dt e^{i q0 t - i E |t|} and doing
the vertex-time integrals ordering by ordering:

    I_M = (-1)^n (2/pi)^L int prod_l d^3k_l  prod_e 1/(2 E_e)
          * sum_{orderings s of the V vertices} prod_{j=1}^{V-1} 1/(C_j^s + P_j^s),

    E_e   = sqrt(|q_e|^2 + m_e^2)        on-shell energy of edge e,
    C_j^s = sum of E_e over the edges joining the first j vertices of s to the rest,
    P_j^s = external energy flowing into the first j vertices.

This is algebraically equivalent to the loop-tree-duality (LTD) representation:
both are the result of the same energy integrals. The ordering form is used
because it has no spurious (dual) singularities, so no cancellations between terms.
We drop the overall sign (-1)^n and integrate I = (-1)^n I_M, which equals the
Euclidean-convention integral of integrands.py when all external energies are 0.

Below threshold (every channel s_S < (sum of masses cut by S)^2) all C+P > 0, so the
integrand is smooth, positive and bounded, but it is NOT a product of quadratic
propagators: momtrop's Gaussian step cannot reproduce it exactly. Instead we sample
the spatial momenta with a D = 3 Euclidean sampling graph whose propagators are
E_e^2 = |q_e|^2 + m_e^2, with powers nu_e chosen to match the large-|k| fall-off
(default (2n-L)/(2n), which gives the same superficial degree as the 4D integral).
N(k) = g(k) prod E_e^(2 nu_e) is then a non-trivial bounded function even when the
sampling graph has the right masses, which is the job of the learnable stages.

Not covered yet: kinematics above threshold. There some C+P vanish inside the
integration region and the integrand needs a contour deformation (or a
threshold subtraction) before any of this applies.
"""

from itertools import permutations
from math import pi

import numpy as np
from scipy import integrate

from integrands import Integrand
from tropical import ParametricIntegral


class LTDGraph:
    """Scalar graph with Minkowski kinematics.

    edges: list of (tail, head) vertex pairs, the orientation of q_e.
    M: (n, L) loop routing; c: (n, 4) external part of q_e as (E, px, py, pz).
    """

    def __init__(self, edges, M, c, m):
        self.edges = list(edges)
        self.M = np.atleast_2d(np.asarray(M, int))
        self.c = np.asarray(c, float)
        self.n, self.L = self.M.shape
        self.V = 1 + max(max(e) for e in self.edges)
        self.m = np.asarray(m, float) * np.ones(self.n)
        inc = np.zeros((self.V, self.n))  # +1 if edge leaves the vertex, -1 if it enters
        for e, (t, h) in enumerate(self.edges):
            inc[t, e] += 1
            inc[h, e] -= 1
        if np.any(inc @ self.M != 0):
            raise ValueError("routing M does not conserve loop momentum at the vertices")
        self.p_in = inc @ self.c  # external four-momentum entering each vertex
        # every proper vertex subset S, as a bitmask: edges cut by S and energy entering S
        self.subsets = list(range(1, (1 << self.V) - 1))
        idx = {S: i for i, S in enumerate(self.subsets)}
        inS = lambda S, v: S >> v & 1
        self.cut = np.array([[inS(S, t) != inS(S, h) for (t, h) in self.edges] for S in self.subsets], float)
        self.P = np.array([sum(self.p_in[v, 0] for v in range(self.V) if inS(S, v)) for S in self.subsets])
        chains = []
        for order in permutations(range(self.V)):
            S, chain = 0, []
            for v in order[:-1]:
                S |= 1 << v
                chain.append(idx[S])
            chains.append(chain)
        self.chains = np.array(chains)  # (V!, V-1) indices into subsets
        self.check_below_threshold()

    def check_below_threshold(self):
        """C_S >= sqrt(|p_S|^2 + (cut mass)^2) for every loop momentum, so C+P > 0
        everywhere iff s_S < (cut mass)^2 for every vertex subset S."""
        for S, cut in zip(self.subsets, self.cut):
            pS = sum(self.p_in[v] for v in range(self.V) if S >> v & 1)
            s = pS[0] ** 2 - pS[1:] @ pS[1:]
            if s >= (cut @ self.m) ** 2:
                raise ValueError(f"above threshold in channel {S:b}: s = {s:.4g} >= {(cut @ self.m) ** 2:.4g}")

    def energies(self, k):
        """k: (N, L, 3) loop three-momenta -> on-shell energies (N, n)."""
        q = np.einsum("ei,niu->neu", self.M, k) + self.c[None, :, 1:]
        return np.sqrt(np.sum(q * q, axis=-1) + self.m**2)

    def integrand(self, k3):
        """g(k) for the measure d^(3L)k / pi^(3L/2); k3: (N, 3L)."""
        E = self.energies(k3.reshape(len(k3), self.L, 3))
        inv = 1.0 / (E @ self.cut.T + self.P)  # (N, subsets)
        topt = np.prod(inv[:, self.chains], axis=2).sum(axis=1)
        return pi ** (1.5 * self.L) * (2 / pi) ** self.L * topt / np.prod(2 * E, axis=1)

    def parametric(self):
        """The same integral in Feynman parameters (Minkowski metric), for references."""
        return ParametricIntegral(self.M, self.c, self.m, metric=[-1, 1, 1, 1], allow_signed=True)

    def sampling_graph(self, m=None, nu=None):
        """D = 3 Euclidean graph with propagators |q_e|^2 + m_e^2 = E_e^2."""
        nu = (2 * self.n - self.L) / (2 * self.n) if nu is None else nu
        return ParametricIntegral(self.M, self.c[:, 1:], self.m if m is None else m, nu=nu, dim=3)


def triangle_graph(m=1.0, p1=(0.9, 0.2, 0.3, 0.0), p2=(0.5, -0.4, 0.0, 0.6)):
    p1, p2 = np.array(p1, float), np.array(p2, float)
    return LTDGraph([(0, 1), (1, 2), (2, 0)], [[1], [1], [1]], [np.zeros(4), p1, p1 + p2], m)


def kite_graph(m=1.0, p=(1.5, 0.5, 0.0, 0.0)):
    """Propagators k, k-p, l, l-p, k-l as in integrands.kite; p enters vertex 0, leaves vertex 3."""
    p = np.array(p, float)
    edges = [(0, 1), (2, 0), (1, 3), (3, 2), (1, 2)]
    M = [[1, 0], [1, 0], [0, 1], [0, 1], [1, -1]]
    return LTDGraph(edges, M, [np.zeros(4), -p, np.zeros(4), -p, np.zeros(4)], m)


def minkowski_sq(p):
    p = np.asarray(p, float)
    return p[0] ** 2 - p[1:] @ p[1:]


def triangle_reference(graph):
    pg = graph.parametric()
    val, _ = integrate.dblquad(lambda y, x: pg.simplex_integrand(np.array([[x, y]]))[0], 0, 1, 0, 1,
                               epsabs=1e-12, epsrel=1e-11)
    return val


# Two-loop references from validate_ltd.py (VEGAS in Feynman parameters, 10 x 2M
# evaluations after adaptation), quoted with their errors.
KITE_MINK_REFERENCES = {
    "kite_mink": (1.1468142, 2.8e-5),
    "kite_mink_near": (2.7503365, 9.1e-5),
}


def ltd_integrand(graph, name, description, reference, scale=1.0):
    return Integrand(name=name, description=description, momentum_integrand=graph.integrand,
                     reference=reference, scale=scale, dim=3 * graph.L,
                     meta=dict(ltd=graph, graph=graph.sampling_graph))


def all_ltd_integrands():
    """Minkowski kinematics below threshold, all internal masses 1."""
    t1 = triangle_graph()
    t2 = triangle_graph(p1=(1.2, 0.3, 0.0, 0.0), p2=(0.8, -0.3, 0.2, 0.0))
    k1 = kite_graph()
    k2 = kite_graph(p=(2.0, 0.4, 0.0, 0.0))
    out = [
        ltd_integrand(t1, "triangle_mink", "massive triangle, timelike and spacelike legs, s12 = 1.47", triangle_reference(t1)),
        ltd_integrand(t2, "triangle_mink_near", "massive triangle near threshold, s12 = 3.96 (threshold 4)",
                      triangle_reference(t2)),
    ]
    for g, nm, desc in [(k1, "kite_mink", "massive kite, p^2 = 2"),
                        (k2, "kite_mink_near", "massive kite near threshold, p^2 = 3.84 (threshold 4)")]:
        out.append(ltd_integrand(g, nm, desc, KITE_MINK_REFERENCES[nm][0]))
    return out
