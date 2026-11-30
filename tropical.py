"""Tropical Monte Carlo sampling in Feynman-parameter space, any loop number.

Implements the algorithm of M. Borinsky, "Tropical Monte Carlo quadrature for
Feynman integrals" (arXiv:2008.12310) for scalar integrals with Euclidean
kinematics, propagator powers nu_e > 0 and D = 4 (any D via `dim`):

    int prod_i d^4k_i/pi^2  prod_e 1/(p_e^2 + m_e^2)^nu_e
        = Gamma(w)/prod Gamma(nu_e) int_{P^{n-1}} Omega prod a_e^(nu_e-1) U^(w-D/2) F^(-w),
    w = sum nu_e - L D/2,

where the propagator momenta are p_e = sum_i M[e,i] k_i + c_e. The Symanzik
polynomials come from the quadratic form sum_e a_e (p_e^2 + m_e^2) =
k^T A k + 2 B.k + C:  U = det A,  F = U C - B^T adj(A) B.

Every polynomial is replaced by its tropical approximation (largest monomial,
coefficients dropped). When the Newton polytopes are generalized permutahedra
(true for U always; for F with Euclidean kinematics in the cases used here,
checked numerically by `check_tropical_volume`), the tropical integrand is a
single monomial in each ordering sector of the a_e and can be sampled exactly.

Limits, stated plainly:
- coefficients are ignored, so mass hierarchies are invisible to the sampler;
- the momentum-space version built on this sampler is in momtrop.py.
"""

from itertools import combinations
from math import gamma, prod

import numpy as np
import sympy as sp

D = 4


class ParametricIntegral:
    """Scalar L-loop integral, Euclidean, given by its momentum routing.

    M: (n, L) integer routing matrix; c: (n, 4) external part of each
    propagator momentum; m: masses (scalar or length n); nu: propagator powers.
    """

    def __init__(self, M, c, m=0.0, nu=1.0, dim=D, metric=None, allow_signed=False):
        """dim: spacetime dimension (3 for the spatial integrals of ltd.py).
        metric: signs used in the external-momentum products c_e.c_f, default all +1.
        Minkowski kinematics continued to Euclidean loop momenta use (-1, 1, 1, 1):
        then D_e = -(q_e^2 - m_e^2) and F has signed coefficients, which is fine for
        evaluating f below threshold (allow_signed=True) but not for tropical sampling."""
        M = np.atleast_2d(np.asarray(M, int))
        c = np.asarray(c, float)
        self.n, self.L = M.shape
        self.D = dim
        self.metric = np.ones(dim) if metric is None else np.asarray(metric, float)
        self.allow_signed = allow_signed
        self.nu = np.asarray(nu, float) * np.ones(self.n)
        self.w = float(self.nu.sum()) - self.L * dim / 2
        if self.w <= 0:
            raise ValueError(f"not finite in D={dim}: superficial degree w = {self.w}")
        m2 = np.asarray(m, float) ** 2 * np.ones(self.n)
        self.M, self.c, self.m2 = M, c, m2
        self.prefactor = gamma(self.w) / prod(gamma(v) for v in self.nu)
        a = sp.symbols(f"a0:{self.n}", positive=True)
        A = sp.zeros(self.L, self.L)
        Bmu = [sp.zeros(self.L, 1) for _ in range(dim)]
        C = 0
        for e in range(self.n):
            Me = sp.Matrix(M[e])
            A += a[e] * Me * Me.T
            for mu in range(dim):
                Bmu[mu] += a[e] * sp.nsimplify(c[e, mu]) * Me
            C += a[e] * sp.nsimplify(float(np.dot(c[e] * self.metric, c[e]) + m2[e]))
        U = sp.expand(A.det())
        adj = A.adjugate()
        F = sp.expand(U * C - sum(s * (B.T * adj * B)[0, 0] for s, B in zip(self.metric, Bmu)))
        self.U_poly, self.F_poly = self._monomials(U, a), self._monomials(F, a)

    def _monomials(self, expr, a):
        terms = sp.Poly(expr, *a).terms()
        V = np.array([t[0] for t in terms], int)
        coef = np.array([float(t[1]) for t in terms])
        if not self.allow_signed and np.any(coef < -1e-12 * np.abs(coef).max()):
            raise ValueError("negative coefficient: kinematics not Euclidean")
        keep = np.abs(coef) > 1e-12 * np.abs(coef).max()
        return V[keep], coef[keep]

    @staticmethod
    def _eval(poly, la):
        V, coef = poly
        return np.exp(la @ V.T) @ coef

    @staticmethod
    def _eval_trop(poly, la):
        return np.exp(np.max(la @ poly[0].T, axis=1))

    def f(self, a):
        """Projective integrand, homogeneous of degree -n:
        Gamma(w)/prod Gamma(nu) prod a^(nu-1) U^(w-D/2) F^(-w)."""
        la = np.log(a)
        return (self.prefactor * np.exp(la @ (self.nu - 1))
                * self._eval(self.U_poly, la) ** (self.w - self.D / 2) * self._eval(self.F_poly, la) ** (-self.w))

    def f_trop(self, a):
        la = np.log(a)
        return (np.exp(la @ (self.nu - 1))
                * self._eval_trop(self.U_poly, la) ** (self.w - self.D / 2) * self._eval_trop(self.F_poly, la) ** (-self.w))

    def U_F(self, a):
        la = np.log(a)
        return self._eval(self.U_poly, la), self._eval(self.F_poly, la)

    def propagators(self, k):
        """D_e = p_e^2 + m_e^2 for loop momenta k of shape (N, L, D)."""
        p = np.einsum("ei,niu->neu", self.M, k) + self.c[None]
        return np.sum(p * p, axis=-1) + self.m2

    def sample_momenta(self, lam, rng=None, z=None):
        """Draw k ~ exp(-sum_e lam_e D_e(k)), a Gaussian; returns (N, L, D).
        Pass z (N, L, D) to use given standard-normal variables instead of rng."""
        A = np.einsum("ei,ne,ej->nij", self.M, lam, self.M)
        B = np.einsum("ei,ne,eu->niu", self.M, lam, self.c)
        k0 = -np.linalg.solve(A, B)
        chol = np.linalg.cholesky(np.linalg.inv(2 * A))
        if z is None:
            z = rng.standard_normal(k0.shape)
        return k0 + chol @ z

    @staticmethod
    def to_simplex(x):
        """Stick-breaking map [0,1]^(n-1) -> simplex sum(a) = 1; returns a and Jacobian."""
        x = np.clip(np.asarray(x, float), 1e-15, 1 - 1e-15)
        N, d = x.shape
        a = np.empty((N, d + 1))
        rest, jac = np.ones(N), np.ones(N)
        for i in range(d):
            a[:, i] = rest * x[:, i]
            jac *= rest
            rest = rest * (1 - x[:, i])
        a[:, d] = rest
        return a, jac

    def simplex_integrand(self, x):
        """The integrand on [0,1]^(n-1), so VEGAS and the flow integrate the same function."""
        a, jac = self.to_simplex(x)
        return self.f(a) * jac


def OneLoopScalar(q, m=0.0):
    """One-loop graph with propagators (k + q_e)^2 + m_e^2."""
    q = np.asarray(q, float)
    return ParametricIntegral(np.ones((len(q), 1), int), q, m)


class TropicalSampler:
    """Exact sampler for the tropical integrand f^tr, chart max(a) = 1."""

    def __init__(self, graph: ParametricIntegral):
        self.g = graph
        n = graph.n
        full = (1 << n) - 1
        members = lambda B: [e for e in range(n) if B >> e & 1]

        def z(poly, B):  # max over monomials of the degree in the variables of B
            return 0 if B == 0 else int(np.max(poly[0][:, members(B)].sum(axis=1)))

        if graph.allow_signed:
            raise ValueError("tropical sampling needs Euclidean kinematics (positive coefficients)")
        a_exp, b_exp = graph.w - graph.D / 2, -graph.w  # f^tr = U^a F^b
        zU_full, zF_full = z(graph.U_poly, full), z(graph.F_poly, full)
        self.omega = {}
        for B in range(1, full):
            rest = full & ~B
            self.omega[B] = (graph.nu[members(B)].sum()
                             + a_exp * (zU_full - z(graph.U_poly, rest))
                             + b_exp * (zF_full - z(graph.F_poly, rest)))
            if self.omega[B] <= 0:
                raise ValueError(f"tropical integral diverges: omega({members(B)}) = {self.omega[B]}")
        # J(B) = (1/omega(B)) sum_{e in B} J(B \ e),  J(0) = 1
        self.J = {0: 1.0}
        for size in range(1, n):
            for combo in combinations(range(n), size):
                B = sum(1 << e for e in combo)
                self.J[B] = sum(self.J[B & ~(1 << e)] for e in combo) / self.omega[B]
        self.I_trop = sum(self.J[full & ~(1 << e)] for e in range(n))
        self.n, self.full = n, full

    def sample(self, N, rng):
        n = self.n
        a = np.empty((N, n))
        state = np.full(N, self.full)
        cur = np.ones(N)
        for step in range(n):
            for B in np.unique(state):
                idx = np.nonzero(state == B)[0]
                cand = [e for e in range(n) if B >> e & 1]
                p = np.array([self.J[B & ~(1 << e)] for e in cand])
                choice = rng.choice(len(cand), size=len(idx), p=p / p.sum())
                if step > 0:  # ratio a_e / a_previous ~ t^(omega(B)-1) on (0,1)
                    cur[idx] *= rng.random(len(idx)) ** (1.0 / self.omega[B])
                for j, e in enumerate(cand):
                    sel = idx[choice == j]
                    a[sel, e] = cur[sel]
                    state[sel] = B & ~(1 << e)
        return a

    def weights(self, N, seed=0, chunk=200_000):
        """i.i.d. weights f/p with p = f^tr / I^tr; their mean estimates the integral."""
        rng = np.random.default_rng(seed)
        out = []
        for i in range(0, N, chunk):
            a = self.sample(min(chunk, N - i), rng)
            out.append(self.g.f(a) * self.I_trop / self.g.f_trop(a))
        return np.concatenate(out)

    # --- deterministic version, for the hybrid samplers --------------------------
    def from_cube(self, u):
        """Map u in [0,1]^(n-1) to a (chart max(a) = 1) so that uniform u gives
        exactly the tropical density p = f^tr / I_trop.

        Each step makes one discrete choice (which edge comes next) and draws one
        ratio t. The choice is taken from a uniform variable by inverse CDF and
        the leftover fraction is recycled as the uniform for t. Step 0 (the
        largest edge) has no t, so u_0 feeds steps 0 and 1; u_{k-1} feeds step k.
        """
        u = np.clip(np.asarray(u, float), 1e-15, 1 - 1e-15)
        N, n = u.shape[0], self.n
        a = np.empty((N, n))
        state = np.full(N, self.full)
        cur = np.ones(N)
        v = u[:, 0].copy()
        for step in range(n):
            if step >= 2:
                v = u[:, step - 1].copy()
            for B in np.unique(state):
                idx = np.nonzero(state == B)[0]
                cand = [e for e in range(n) if B >> e & 1]
                p = np.array([self.J[B & ~(1 << e)] for e in cand])
                p /= p.sum()
                hi = np.cumsum(p)
                j = np.minimum(np.searchsorted(hi, v[idx], side="right"), len(cand) - 1)
                lo = hi[j] - p[j]
                rho = np.clip((v[idx] - lo) / p[j], 1e-300, 1.0)
                if step > 0:
                    cur[idx] *= rho ** (1.0 / self.omega[B])
                else:
                    v[idx] = rho  # leftover feeds step 1
                for jj, e in enumerate(cand):
                    sel = idx[j == jj]
                    a[sel, e] = cur[sel]
                    state[sel] = B & ~(1 << e)
        return a

    def pulled_back_integrand(self, u):
        """h(u) = f/p at a = from_cube(u). Its integral over the cube is the
        Feynman integral, and it is bounded wherever the tropical weight is.
        Any cube sampler (VEGAS, a flow) run on h starts from tropical sampling
        and only has to learn the corrections f/f^tr, e.g. mass scales."""
        a = self.from_cube(u)
        return self.g.f(a) * self.I_trop / self.g.f_trop(a)

    def check_tropical_volume(self, N=2_000_000, seed=0):
        """Independent check of the sector algebra: integrate f^tr over the simplex
        with plain MC and compare with the I_trop the recursion predicts. A mismatch
        means the Newton polytopes are not generalized permutahedra."""
        x = np.random.default_rng(seed).random((N, self.n - 1))
        a, jac = self.g.to_simplex(x)
        v = self.g.f_trop(a) * jac
        return v.mean(), v.std() / np.sqrt(N), self.I_trop
