"""
1D Bose-Hubbard ring, PBC, L sites / N bosons.

    H = -J sum_<ij> (b_i^dag b_j + h.c.)  +  (U/2) sum_i n_i (n_i - 1)

Exact enumeration + sparse ED, used as ground truth for the NNVMC run.
Convention matches Q-stage/lattice.py (PBC neighbours, fixed particle sector).
"""
import numpy as np
from itertools import product
from math import comb
import scipy.sparse as sp
import scipy.sparse.linalg as spla


# ---------- Hilbert space --------------------------------------------------- #
def enumerate_fock_bosons(L: int, N: int) -> np.ndarray:
    """All occupation vectors n in Z_{>=0}^L with sum n = N. Shape (D, L)."""
    out = []

    def rec(pos, left, cur):
        if pos == L - 1:
            out.append(cur + [left])
            return
        for k in range(left + 1):
            rec(pos + 1, left - k, cur + [k])

    rec(0, N, [])
    return np.array(out, dtype=np.int32)


def dim_bosons(L: int, N: int) -> int:
    return comb(L + N - 1, N)


def index_map(basis: np.ndarray) -> dict:
    return {tuple(int(x) for x in row): i for i, row in enumerate(basis)}


# ---------- Hamiltonian ----------------------------------------------------- #
def bonds(L: int):
    """Nearest-neighbour bonds on a ring."""
    return [(i, (i + 1) % L) for i in range(L)]


def hop_connections(n: np.ndarray, L: int):
    """
    All states connected to |n> by -J b_i^dag b_j on ring bonds.
    Yields (new_occupation, matrix_element_without_-J) = sqrt(n_j * (n_i + 1)).
    """
    for (a, b) in bonds(L):
        for (i, j) in ((a, b), (b, a)):   # b_i^dag b_j : move a boson j -> i
            if n[j] > 0:
                m = n.copy()
                m[j] -= 1
                m[i] += 1
                yield m, np.sqrt(n[j] * (n[i] + 1.0))


def build_hamiltonian(L: int, N: int, J: float, U: float):
    basis = enumerate_fock_bosons(L, N)
    idx = index_map(basis)
    D = len(basis)

    rows, cols, vals = [], [], []
    for a, n in enumerate(basis):
        rows.append(a); cols.append(a)
        vals.append(0.5 * U * np.sum(n * (n - 1.0)))
        for m, amp in hop_connections(n, L):
            b = idx[tuple(int(x) for x in m)]
            rows.append(b); cols.append(a); vals.append(-J * amp)

    H = sp.csr_matrix((vals, (rows, cols)), shape=(D, D))
    return H, basis, idx


def ground_state(L: int, N: int, J: float, U: float):
    H, basis, idx = build_hamiltonian(L, N, J, U)
    if H.shape[0] < 500:
        w, v = np.linalg.eigh(H.toarray())
        E0, psi = w[0], v[:, 0]
    else:
        w, v = spla.eigsh(H, k=1, which="SA", maxiter=5000)
        E0, psi = w[0], v[:, 0]
    psi = psi / np.linalg.norm(psi)
    if psi[np.argmax(np.abs(psi))] < 0:
        psi = -psi          # Perron-Frobenius: choose the positive gauge
    return float(E0), psi, basis, idx


# ---------- Exact observables ----------------------------------------------- #
def obdm_exact(psi, basis, idx, L):
    """One-body density matrix rho[i,j] = <b_i^dag b_j>."""
    rho = np.zeros((L, L))
    p2 = psi ** 2
    for a, n in enumerate(basis):
        for i in range(L):
            rho[i, i] += p2[a] * n[i]
        for j in range(L):
            if n[j] == 0:
                continue
            for i in range(L):
                if i == j:
                    continue
                m = n.copy(); m[j] -= 1; m[i] += 1
                b = idx[tuple(int(x) for x in m)]
                rho[i, j] += psi[b] * psi[a] * np.sqrt(n[j] * (n[i] + 1.0))
    return rho


def observables_exact(L, N, J, U):
    E0, psi, basis, idx = ground_state(L, N, J, U)
    p2 = psi ** 2
    n_i = (p2[:, None] * basis).sum(0)
    n2 = (p2[:, None] * basis.astype(float) ** 2).sum(0)
    dbl = float((p2 * (basis * (basis - 1)).sum(1)).mean() * 0 +
                (p2 * (basis * (basis - 1)).sum(1)).sum() / L)   # <n(n-1)> per site
    rho = obdm_exact(psi, basis, idx, L)

    # translation-averaged g1(r) and momentum distribution
    g1 = np.array([np.mean([rho[i, (i + r) % L] for i in range(L)]) for r in range(L)])
    k = 2 * np.pi * np.arange(L) / L
    nk = np.array([np.sum(g1 * np.cos(kk * np.arange(L))) for kk in k])

    return dict(
        E0=E0, E_per_site=E0 / L,
        E_int=0.5 * U * dbl * L / L,          # per site
        dbl_occ=dbl,                          # <n_i(n_i-1)>
        var_n=float((n2 - n_i ** 2).mean()),
        g1=g1, nk=nk,
        condensate_fraction=float(nk[0] / N),
        psi=psi, basis=basis, idx=idx,
    )


if __name__ == "__main__":
    for L in (6, 8):
        for U in (2.0, 8.0, 20.0):
            o = observables_exact(L, L, 1.0, U)
            print(f"L=N={L}  U/J={U:5.1f}  D={dim_bosons(L,L):7d}  "
                  f"E0={o['E0']:11.6f}  E/L={o['E_per_site']:9.6f}  "
                  f"<n(n-1)>={o['dbl_occ']:.5f}  var(n)={o['var_n']:.5f}  "
                  f"f_c={o['condensate_fraction']:.5f}")


# ---------- static structure factor (exact) --------------------------------- #
def structure_factor_exact(psi, basis, L):
    """
    S(q) = [ <rho_q rho_-q> - |<rho_q>|^2 ] / L,   rho_q = sum_j e^{-i q j} n_j.

    In the real-space occupation basis rho_q is diagonal, so this is a plain
    weighted average. Equivalent to the k-space form sum_k b*_k b_{k+q}.
    """
    p2 = np.abs(psi) ** 2
    p2 = p2 / p2.sum()
    j = np.arange(L)
    S = np.zeros(L)
    for m in range(L):
        q = 2 * np.pi * m / L
        rho = basis @ np.exp(-1j * q * j)          # (D,)
        S[m] = (np.sum(p2 * np.abs(rho) ** 2)
                - np.abs(np.sum(p2 * rho)) ** 2).real / L
    return S
