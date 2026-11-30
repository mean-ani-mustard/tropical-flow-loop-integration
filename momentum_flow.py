"""Full momentum-space hybrid: learnable sector, ratios, Schwinger scale and loop momenta.

The momentum sector hybrid (sector_flow.MomentumSectorTable) learns only the
sector and the Feynman-parameter ratios; the Schwinger scale r and the
Gaussian loop momenta k are drawn from fixed distributions, so it cannot learn
how the numerator N(k) = g(k) prod D_e^nu_e varies with k. Here those steps
get a second flow:

    sigma ~ P(sigma)                          learnable categorical (init: tropical)
    rho   ~ q1(rho | sigma)                   flow on [0,1]^(n-1)
    a     = A_sigma(rho)
    (u_r, u_k) ~ q2(. | sigma, rho)           flow on [0,1]^(1+DL)
    r     = Gamma^-1(u_r; w) * U(a)/F(a)      inverse CDF of the tropical radial law
    k     = k0(r a) + chol(r a) Phi^-1(u_k)   inverse CDF of the Gaussian

Uniform (u_r, u_k) reproduces exactly the fixed steps of momtrop.py, so the
density of (r, k) is the fixed one times q2, and the weight is

    w = N(k) * [f/p_trop](a) * P_trop(sigma) / (P(sigma) q1(rho|sigma) q2(u|sigma,rho)).

At initialisation (identity flows, P = P_trop) this is momentum tropical
sampling. Everything is trained jointly on Var(w) with the black-box
score-function gradient, so g is still never differentiated.
"""

import time

import numpy as np
import torch
from scipy.special import gammaincinv, ndtri
from torch import nn

from flow import Flow
from sector_flow import SectorTable

torch.set_default_dtype(torch.float64)


class FullHybrid(nn.Module):
    def __init__(self, momentum_tropical, **flow_kw):
        super().__init__()
        self.mt = momentum_tropical
        self.table = SectorTable(momentum_tropical.ts)
        g = momentum_tropical.graph
        self.n, self.L = g.n, g.L
        self.logits = nn.Parameter(torch.from_numpy(np.log(self.table.P_trop)).clone())
        self.register_buffer("ctx", torch.from_numpy(self.table.context))
        self.flow1 = Flow(self.n - 1, n_context=self.n**2, **flow_kw)
        self.D = g.D
        self.flow2 = Flow(1 + g.D * self.L, n_context=self.n**2 + self.n - 1, **flow_kw)

    def _ctx2(self, sect, rho):
        return torch.cat([self.ctx[sect], rho], dim=1)

    @torch.no_grad()
    def sample(self, N, generator):
        probs = torch.softmax(self.logits, 0)
        sect = torch.multinomial(probs, N, replacement=True, generator=generator)
        rho, lq1 = self.flow1.sample(N, generator=generator, ctx=self.ctx[sect])
        u, lq2 = self.flow2.sample(N, generator=generator, ctx=self._ctx2(sect, rho))
        return sect, rho, u, torch.log(probs[sect]) + lq1 + lq2

    def log_q(self, sect, rho, u):
        return (torch.log_softmax(self.logits, 0)[sect] + self.flow1.log_q(rho, self.ctx[sect])
                + self.flow2.log_q(u, self._ctx2(sect, rho)))

    def integrand(self, sect, rho, u):
        """Weight under the fixed (untrained) steps: N(k) [f/p_trop](a) P_trop(sigma)."""
        g, ts, tab = self.mt.graph, self.mt.ts, self.table
        a = tab.alpha(sect, rho)
        U, F = g.U_F(a)
        u = np.clip(u, 1e-15, 1 - 1e-15)
        r = gammaincinv(g.w, u[:, 0]) * U / F
        z = ndtri(u[:, 1:]).reshape(len(a), self.L, self.D)
        k = g.sample_momenta(r[:, None] * a, z=z)
        Nk = self.mt.g(k.reshape(len(a), -1)) * np.exp(np.log(g.propagators(k)) @ g.nu)
        return Nk * g.f(a) * ts.I_trop / g.f_trop(a) * tab.P_trop[sect]

    def weights_batch(self, N, generator):
        sect, rho, u, logq = self.sample(N, generator)
        fx = self.integrand(sect.numpy(), rho.numpy(), u.numpy())
        return sect, rho, u, torch.from_numpy(fx) / torch.exp(logq)


def train_full_hybrid(momentum_tropical, epochs=300, batch=4096, lr=3e-3, seed=0, log_every=50, **flow_kw):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = FullHybrid(momentum_tropical, **flow_kw)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    t0 = time.time()
    for ep in range(epochs):
        sect, rho, u, w = model.weights_batch(batch, gen)
        w2 = (w**2).detach()
        loss = -(w2 * model.log_q(sect, rho, u)).mean() / w2.mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if log_every and (ep % log_every == 0 or ep == epochs - 1):
            m = w.mean().item()
            print(f"    epoch {ep:4d}  est {m:+.6f}  rel sd/sample {(w.std() / abs(m)).item():8.3f}  ({time.time() - t0:5.1f}s)")
    return model


@torch.no_grad()
def full_hybrid_weights(model, N, seed=1, chunk=65536):
    gen = torch.Generator().manual_seed(seed)
    return np.concatenate([model.weights_batch(min(chunk, N - i), gen)[3].numpy() for i in range(0, N, chunk)])
