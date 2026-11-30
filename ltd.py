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

    def __init__(self, edges, M, c, m, allow_above=False):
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
        self.above = self.channels_above_threshold()
        self.deformation = None
        if self.above and not allow_above:
            raise ValueError(f"above threshold in channels {[f'{self.subsets[i]:b}' for i in self.above]}; "
                             "pass allow_above=True and call set_deformation()")

    def channels_above_threshold(self):
        """C_S >= sqrt(|p_S|^2 + (cut mass)^2) for every loop momentum, so C+P > 0
        everywhere iff s_S < (cut mass)^2 for every vertex subset S. Returns the
        indices of the subsets whose C_S + P_S can vanish (s_S above threshold, P_S < 0)."""
        out = []
        for i, (S, cut) in enumerate(zip(self.subsets, self.cut)):
            pS = sum(self.p_in[v] for v in range(self.V) if S >> v & 1)
            s = pS[0] ** 2 - pS[1:] @ pS[1:]
            if s >= (cut @ self.m) ** 2 and self.P[i] < 0:
                out.append(i)
        return out

    # --- contour deformation above threshold ----------------------------------------
    def find_source(self):
        """A point K* in R^(3L) inside every threshold region {C_S + P_S <= 0}: the
        minimiser of max_S (C_S + P_S). Each C_S is convex in K (a sum of convex E_e),
        so the regions are convex and K* exists iff they have a common point."""
        from scipy.optimize import minimize

        idx = np.array(self.above)
        obj = lambda K: np.max(self.energies(K.reshape(1, self.L, 3)) @ self.cut[idx].T + self.P[idx])
        best = None
        for start in np.random.default_rng(0).normal(size=(20, 3 * self.L)):
            r = minimize(obj, start, method="Nelder-Mead", options=dict(xatol=1e-10, fatol=1e-12, maxiter=20000))
            if best is None or r.fun < best.fun:
                best = r
        if best.fun >= 0:
            raise ValueError("threshold regions have no common point: needs a multi-source deformation")
        return best.x, best.fun

    def set_deformation(self, lam=0.4, R=1.0, source=None):
        """K -> K + i kappa(K), kappa = -lam h(r) (K - K*), h = (1 + r^2/R^2)^(-1/2), r = |K - K*|.

        On the boundary of a convex region containing K*, (K - K*) points outwards, so
        kappa . grad C_S < 0 there: Im(C_S + P_S) < 0 on every threshold surface, which is
        the -i0 of the Feynman prescription. |kappa| <= lam R, so for lam R small next to
        the masses Re(q_e^2) + m_e^2 > 0 and E_e stays on its principal branch. kappa is
        radial, so the Jacobian is (1 - i lam h)^(3L-1) (1 - i lam h^3)."""
        if source is None:
            source, depth = self.find_source()
        self.deformation = (lam, R, np.asarray(source, float))

    def _deform(self, K):
        lam, R, s = self.deformation
        d = K - s
        h = 1.0 / np.sqrt(1.0 + np.sum(d * d, axis=1) / R**2)
        Kc = K - 1j * lam * h[:, None] * d
        jac = (1 - 1j * lam * h) ** (3 * self.L - 1) * (1 - 1j * lam * h**3)
        return Kc, jac

    def energies(self, k):
        """k: (N, L, 3) loop three-momenta, real or complex -> on-shell energies (N, n)."""
        q = np.einsum("ei,niu->neu", self.M, k) + self.c[None, :, 1:]
        return np.sqrt(np.sum(q * q, axis=-1) + self.m**2)

    def integrand(self, k3):
        """g(k) for the measure d^(3L)k / pi^(3L/2); k3: (N, 3L) real.
        Above threshold (after set_deformation) it is complex and includes the
        deformation Jacobian, so it is still integrated over real k."""
        jac = 1.0
        if self.deformation is not None:
            k3, jac = self._deform(k3)
        elif self.above:
            raise ValueError("above threshold: call set_deformation() first")
        E = self.energies(k3.reshape(len(k3), self.L, 3))
        inv = 1.0 / (E @ self.cut.T + self.P)  # (N, subsets)
        topt = np.prod(inv[:, self.chains], axis=2).sum(axis=1)
        return jac * pi ** (1.5 * self.L) * (2 / pi) ** self.L * topt / np.prod(2 * E, axis=1)

    def branch_margin(self, k3):
        """min over edges of Re(q_e^2) + m_e^2 on the deformed contour (must stay > 0)."""
        Kc, _ = self._deform(k3)
        q = np.einsum("ei,niu->neu", self.M, Kc.reshape(len(k3), self.L, 3)) + self.c[None, :, 1:]
        return np.min(np.real(np.sum(q * q, axis=-1)) + self.m**2)

    def min_imag_on_thresholds(self, k3, tol=0.02):
        """Largest Im(C_S + P_S) among sampled points within tol of a real threshold
        surface (must be < 0)."""
        idx = np.array(self.above)
        Er = self.energies(k3.reshape(len(k3), self.L, 3))
        Kc, _ = self._deform(k3)
        Ec = self.energies(Kc.reshape(len(k3), self.L, 3))
        near = np.abs(Er @ self.cut[idx].T + self.P[idx]) < tol
        im = np.imag(Ec @ self.cut[idx].T)
        return im[near].max() if near.any() else None, int(near.sum())

    def parametric(self):
        """The same integral in Feynman parameters (Minkowski metric), for references."""
        return ParametricIntegral(self.M, self.c, self.m, metric=[-1, 1, 1, 1], allow_signed=True)

    def parametric_deformed(self, lam):
        """Feynman-parameter integrand on the cube [0,1]^(n-1) with the standard deformation
        x_j -> x_j - i lam x_j (1 - x_j) dF/dx_j (F written in the cube variables of the
        stick-breaking map), which gives Im F < 0: the -i0 above threshold. Returns a
        complex function of real x. Independent of the momentum-space deformation."""
        import sympy as sp

        pg = self.parametric()
        n = pg.n
        x = sp.symbols(f"x0:{n - 1}")
        a, rest = [], 1
        for xi in x:
            a.append(rest * xi)
            rest = rest * (1 - xi)
        a.append(rest)
        poly = lambda P: sum(float(c) * sp.prod([ai**int(v) for ai, v in zip(a, V)]) for V, c in zip(*P))
        Fx = sp.expand(poly(pg.F_poly))
        z = [xi - sp.I * lam * xi * (1 - xi) * sp.diff(Fx, xi) for xi in x]
        Jz = sp.Matrix(z).jacobian(sp.Matrix(x))
        zf = sp.lambdify(x, z, "numpy")
        Jf = sp.lambdify(x, Jz, "numpy")

        def f(X):
            X = np.clip(np.asarray(X, float), 1e-14, 1 - 1e-14)
            cols = [X[:, j] for j in range(n - 1)]
            Z = np.stack([np.broadcast_to(v, len(X)) for v in zf(*cols)], axis=1).astype(complex)
            J = np.array(Jf(*cols), dtype=object)
            J = np.stack([np.stack([np.broadcast_to(np.asarray(J[i, j], complex), len(X)) for j in range(n - 1)], -1)
                          for i in range(n - 1)], -2)
            A = np.empty((len(X), n), complex)
            rest, sjac = np.ones(len(X), complex), np.ones(len(X), complex)
            for j in range(n - 1):
                A[:, j] = rest * Z[:, j]
                sjac *= rest
                rest = rest * (1 - Z[:, j])
            A[:, -1] = rest
            mono = lambda P: np.prod(A[:, None, :] ** P[0][None], axis=2) @ P[1]
            U, F = mono(pg.U_poly), mono(pg.F_poly)
            val = pg.prefactor * np.prod(A ** (pg.nu - 1), axis=1) * U ** (pg.w - pg.D / 2) * F ** (-pg.w)
            return val * sjac * np.linalg.det(J)

        return f

    def sampling_graph(self, m=None, nu=None):
        """D = 3 Euclidean graph with propagators |q_e|^2 + m_e^2 = E_e^2."""
        nu = (2 * self.n - self.L) / (2 * self.n) if nu is None else nu
        return ParametricIntegral(self.M, self.c[:, 1:], self.m if m is None else m, nu=nu, dim=3)


def triangle_graph(m=1.0, p1=(0.9, 0.2, 0.3, 0.0), p2=(0.5, -0.4, 0.0, 0.6), allow_above=False):
    p1, p2 = np.array(p1, float), np.array(p2, float)
    return LTDGraph([(0, 1), (1, 2), (2, 0)], [[1], [1], [1]], [np.zeros(4), p1, p1 + p2], m, allow_above)


def kite_graph(m=1.0, p=(1.5, 0.5, 0.0, 0.0), allow_above=False):
    """Propagators k, k-p, l, l-p, k-l as in integrands.kite; p enters vertex 0, leaves vertex 3."""
    p = np.array(p, float)
    edges = [(0, 1), (2, 0), (1, 3), (3, 2), (1, 2)]
    M = [[1, 0], [1, 0], [0, 1], [0, 1], [1, -1]]
    return LTDGraph(edges, M, [np.zeros(4), -p, np.zeros(4), -p, np.zeros(4)], m, allow_above)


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


# Above-threshold references (validate_ltd.py). Triangles: 2D quadrature of the deformed
# Feynman-parameter integrand, the same to 7 digits for deformation strengths 0.3 and 1.
# Kite: VEGAS on the deformed Feynman-parameter integrand (lam = 0.8; lam = 0.3 agrees).
KITE_ABOVE_REFERENCE = (0.08187 + 2.52130j, 0.00026 + 0.00030j)
ABOVE_LAMBDA = 0.8  # momentum-space deformation strength, |kappa| <= ABOVE_LAMBDA * 1


def triangle_above_reference(graph, lam=1.0):
    f = graph.parametric_deformed(lam)
    part = lambda fn: integrate.dblquad(lambda y, x: fn(f(np.array([[x, y]]))[0]), 0, 1, 0, 1,
                                        epsabs=1e-10, epsrel=1e-9)[0]
    return part(np.real) + 1j * part(np.imag)


def all_ltd_above_integrands():
    """Above threshold, internal masses 1: complex integrands on a deformed contour."""
    t1 = triangle_graph(p2=(1.7, -0.4, 0.0, 0.6), allow_above=True)
    t2 = triangle_graph(p1=(2.4, 0.3, 0.0, 0.0), p2=(0.3, -0.5, 0.2, 0.0), allow_above=True)
    k1 = kite_graph(p=(2.5, 0.5, 0.0, 0.0), allow_above=True)
    out = []
    for g, nm, desc, ref in [
        (t1, "triangle_above", "massive triangle, one channel above threshold (s12 = 6.27)", None),
        (t2, "triangle_above2", "massive triangle, two channels above threshold (p1^2 = 5.67, s12 = 7.21)", None),
        (k1, "kite_above", "massive kite above the two-particle threshold, p^2 = 6 (thresholds 4, 9)",
         KITE_ABOVE_REFERENCE[0]),
    ]:
        g.set_deformation(lam=ABOVE_LAMBDA)
        out.append(ltd_integrand(g, nm, desc, triangle_above_reference(g) if ref is None else ref))
    return out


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
