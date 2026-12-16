"""Trusted exact calculations in the same occupation order as the archived solver."""
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh

SOLVER = Path(__file__).resolve().parents[1] / "solver"
if str(SOLVER) not in sys.path:
    sys.path.insert(0, str(SOLVER))
import bose_lattice
import mom_space


@dataclass
class Problem:
    states: np.ndarray
    H: csr_matrix
    basis: str
    sites: int
    bosons: int
    J: float
    U: float
    sector: int | None


def problem(basis="momentum", sites=6, bosons=6, J=1.0, U=8.0, sector=0):
    if basis not in {"position", "momentum"} or not 3 <= sites <= 8 or not 2 <= bosons <= 8:
        raise ValueError("Supported rings have 3–8 sites and 2–8 particles.")
    if not np.isfinite([J, U]).all() or J <= 0:
        raise ValueError("Set finite couplings and J > 0.")
    if basis == "position":
        if sector is not None:
            raise ValueError("Use sector=None for site occupations.")
        H, states, _ = bose_lattice.build_hamiltonian(sites, bosons, J, U)
    else:
        if sector is not None and sector not in range(sites):
            raise ValueError("Invalid lattice momentum sector.")
        states = bose_lattice.enumerate_fock_bosons(sites, bosons)
        if sector is not None:
            states = states[(states @ np.arange(sites)) % sites == sector]
        lookup = bose_lattice.index_map(states)
        rows, cols, values = [], [], []
        dispersion = mom_space.eps_k(sites, J)
        for col, state in enumerate(states):
            rows.append(col); cols.append(col); values.append(dispersion @ state)
            occupied = np.flatnonzero(state)
            for a in occupied:
                for b in occupied:
                    for transfer in range(sites):
                        target, factor = mom_space.apply_pair_scatter(state, a, b, transfer, sites)
                        if factor:
                            rows.append(lookup[tuple(target)])
                            cols.append(col)
                            values.append(U * factor / (2 * sites))
        H = csr_matrix((values, (rows, cols)), shape=(len(states), len(states)))
    error = H - H.T.conjugate()
    if error.nnz and np.max(np.abs(error.data)) > 1e-10:
        raise ArithmeticError("Reference Hamiltonian failed Hermiticity.")
    return Problem(states, H, basis, sites, bosons, J, U, sector)


def exact_state(p, logpsi):
    logpsi = np.asarray(logpsi, dtype=np.complex128)
    if logpsi.shape != (len(p.states),) or not np.isfinite(logpsi).all():
        raise ValueError("Expected one finite log amplitude per basis state.")
    psi = np.exp(logpsi - logpsi.real.max())
    psi /= np.linalg.norm(psi)
    Hpsi = p.H @ psi
    energy = np.vdot(psi, Hpsi).real
    residual = Hpsi - energy * psi
    return psi, float(energy), float(np.vdot(residual, residual).real)


def independent_means(draws):
    """Between-replica SE on independent, post-burn-in trajectory means.

    Correlation within a chain is retained. Shared initial bias or poor exploration can
    invalidate all chains together. A zero estimate is reported as uninformative.
    """
    draws = np.asarray(draws)
    if draws.ndim != 2 or min(draws.shape) < 2 or not np.isfinite(draws).all():
        raise ValueError("Need finite draws [independent chains, retained sweeps].")
    means = draws.real.mean(axis=1)
    se = means.std(ddof=1) / np.sqrt(len(means))
    return dict(E_mc=float(means.mean()), se=float(se) if se > 0 else None,
                imag_mean=float(draws.imag.mean()), chains=len(means),
                draws_per_chain=draws.shape[1], chain_mean_range=[float(means.min()), float(means.max())])


def public_report(p, logpsi, draws, visibility="fullsum"):
    stats = independent_means(draws)
    stats["trial_upper_bound"] = trial_upper_bound(p.sites, p.bosons, p.J, p.U, p.sector)
    if visibility not in {"fullsum", "scalable"}:
        raise ValueError("Unknown visibility profile.")
    if visibility == "fullsum":
        _, e, var = exact_state(p, logpsi)
        stats.update(E_full=e, full_variance=var, mc_minus_full=stats["E_mc"] - e)
    return stats


def trial_upper_bound(sites, particles, J, U, sector):
    """Two explicit unit-filling trial states in the translation-invariant sector."""
    if sector not in (None, 0) or particles != sites:
        return None
    condensate_energy = -2 * J * particles + U * particles * (particles - 1) / (2 * sites)
    return float(min(0.0, condensate_energy))


def score_private(p, logpsi, tolerance_per_site=1e-3):
    """Offline audit in declared space. K=0 on the standard ring uses the global ground state."""
    if tolerance_per_site <= 0:
        raise ValueError("Positive tolerance required.")
    psi, e, _ = exact_state(p, logpsi)
    if len(psi) < 3:
        eig, vectors = np.linalg.eigh(p.H.toarray())
    else:
        eig, vectors = eigsh(p.H, k=2, which="SA", v0=np.random.default_rng(834).normal(size=len(psi)),
                             tol=1e-12)
    order = np.argsort(eig)
    e0 = float(eig[order[0]])
    err = (e - e0) / (p.sites * abs(p.J))
    if err < -1e-9:
        raise ArithmeticError("Rayleigh quotient below ground-state energy.")
    gap = float(eig[order[1]] - e0) if len(eig) > 1 else None
    fidelity = float(abs(np.vdot(vectors[:, order[0]], psi)) ** 2) if gap and gap > 1e-9 else None
    return dict(E0=e0, E_full=e, error_per_site_in_J=err, tolerance=tolerance_per_site,
                energy_goal_met=bool(err <= tolerance_per_site), squared_fidelity=fidelity, gap=gap)
