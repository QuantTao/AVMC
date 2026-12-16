"""Small, enumerable analogue of archived make_sampler_k_occ (fixed K).

Every ordered auxiliary path is paired with its reverse before summing into P.
"""
import numpy as np

from .physics import exact_state


def frozen_trial(states):
    """Analytic development state; an independent frozen-wavefunction instrument check."""
    m = np.arange(states.shape[1])
    features = states @ np.cos(2 * np.pi * m / len(m))
    return 0.18 * features - 0.07 * np.square(states).sum(axis=1) + 0.31j * states[:, 0]


def transition(p, psi, correction):
    if len(p.states) > 256:
        raise ValueError("Dense balance audit is for small sectors (D <= 256).")
    probability = abs(psi) ** 2
    P = np.zeros((len(psi), len(psi)))
    lookup = {tuple(s): i for i, s in enumerate(p.states)}
    for i, x in enumerate(p.states):
        occ = np.flatnonzero(x)
        for a in occ:
            x1 = x.copy(); x1[a] -= 1
            after_a = np.flatnonzero(x1)
            for b in after_a:
                after_b = x1.copy(); after_b[b] -= 1
                forward = 1 / (len(occ) * len(after_a) * (p.sites - 1))
                for q in range(1, p.sites):
                    c, d = (b - q) % p.sites, (a + q) % p.sites
                    y1 = after_b.copy(); y1[c] += 1
                    y = y1.copy(); y[d] += 1
                    j = lookup[tuple(y)]
                    reverse = 1 / (np.count_nonzero(y) * np.count_nonzero(y1) * (p.sites - 1))
                    odds = probability[j] / probability[i]
                    if correction:
                        odds *= reverse / forward
                    P[i, j] += forward * min(1.0, odds)
        P[i, i] += 1.0 - P[i].sum()
    if np.min(P) < -1e-12 or not np.allclose(P.sum(axis=1), 1, rtol=0, atol=1e-12):
        raise ArithmeticError("Invalid transition matrix.")
    return P


def balance_residual(P, psi):
    flux = abs(psi[:, None]) ** 2 * P
    return float(np.max(abs(flux - flux.T)))


def sample(P, local, seed, *, chains=16, retained=600, burn=250):
    """Independent RNG per chain. Save an unthinned trajectory after burn-in."""
    cdf = np.maximum(P, 0).cumsum(axis=1)
    cdf[:, -1] = 1.0
    draws = np.empty((chains, retained), dtype=complex)
    changes = 0
    for row, sequence in enumerate(np.random.SeedSequence(seed).spawn(chains)):
        rng = np.random.default_rng(sequence)
        state = int(rng.integers(len(P)))
        for step, uniform in enumerate(rng.random(burn + retained)):
            previous = state
            state = int(np.searchsorted(cdf[state], uniform, side="right"))
            if step >= burn:
                changes += state != previous
                draws[row, step - burn] = local[state]
    return draws, changes / (chains * retained)


class FrozenReplay:
    def __init__(self, p, corrected=False):
        self.p = p
        self.logpsi = frozen_trial(p.states)
        self.psi, _, _ = exact_state(p, self.logpsi)
        self.local = (p.H @ self.psi) / self.psi
        self.corrected = corrected
        self.P = transition(p, self.psi, self.corrected)

    def restore_balance(self):
        self.corrected = True
        self.P = transition(self.p, self.psi, True)
