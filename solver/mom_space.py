"""
Momentum-space formulation of the 1D Bose-Hubbard ring.

    H = sum_k eps_k n_k  +  (U/2L) sum_{k1,k2,q} b*_{k1+q} b*_{k2-q} b_{k2} b_{k1}
    eps_k = -2 J cos(k),   k = 2 pi m / L

Configurations are occupations {n_k} with sum n_k = N and total momentum
K = sum_k k n_k conserved mod 2pi. Kinetic energy is now DIAGONAL; the
interaction supplies the off-diagonal connections.

This module builds the exact k-space Hamiltonian so the connection tables /
matrix elements can be validated against the real-space ED in bose_lattice.py.
"""
import numpy as np
from bose_lattice import enumerate_fock_bosons, index_map


def eps_k(L, J):
    m = np.arange(L)
    return -2.0 * J * np.cos(2 * np.pi * m / L)


def interaction_terms(L):
    """All (k1, k2, q) index triples, in units of m (k = 2 pi m / L)."""
    k1, k2, q = np.meshgrid(np.arange(L), np.arange(L), np.arange(L),
                            indexing="ij")
    return k1.ravel(), k2.ravel(), q.ravel()


def apply_pair_scatter(n, k1, k2, q, L):
    """
    <n'| b*_{k1+q} b*_{k2-q} b_{k2} b_{k1} |n>  (normal-ordered, applied R to L).
    Returns (n', amplitude) or (None, 0.0).
    """
    m = n.copy().astype(np.int64)
    if m[k1] <= 0:
        return None, 0.0
    a = np.sqrt(m[k1]); m[k1] -= 1
    if m[k2] <= 0:
        return None, 0.0
    a *= np.sqrt(m[k2]); m[k2] -= 1
    k3 = (k2 - q) % L
    a *= np.sqrt(m[k3] + 1); m[k3] += 1
    k4 = (k1 + q) % L
    a *= np.sqrt(m[k4] + 1); m[k4] += 1
    return m, a


def total_momentum(n, L):
    return int(np.dot(np.arange(L), n) % L)


def build_hamiltonian_k(L, N, J, U):
    """Exact H in the momentum occupation basis (same dimension as real space)."""
    basis = enumerate_fock_bosons(L, N)
    idx = index_map(basis)
    D = len(basis)
    e = eps_k(L, J)
    K1, K2, Q = interaction_terms(L)

    H = np.zeros((D, D))
    for a, n in enumerate(basis):
        H[a, a] += float(np.dot(e, n))
        for k1, k2, q in zip(K1, K2, Q):
            m, amp = apply_pair_scatter(n, k1, k2, q, L)
            if amp == 0.0:
                continue
            b = idx[tuple(int(v) for v in m)]
            H[b, a] += U / (2.0 * L) * amp
    return H, basis, idx


if __name__ == "__main__":
    from bose_lattice import ground_state
    for L in (4, 6):
        for U in (2.0, 8.0):
            Hk, basis, idx = build_hamiltonian_k(L, L, 1.0, U)
            wk = np.linalg.eigvalsh(Hk)
            E_real, _, _, _ = ground_state(L, L, 1.0, U)
            # momentum sectors
            Ks = np.array([total_momentum(n, L) for n in basis])
            E0k = wk[0]
            print(f"L=N={L} U={U:5.1f} | E0(k-space)={E0k:.8f}  "
                  f"E0(real-space)={E_real:.8f}  diff={abs(E0k-E_real):.2e} "
                  f"| dim(K=0)={int((Ks==0).sum())}/{len(basis)}")
