"""
Bosonic Q-stage: transformer neural quantum state for softcore bosons.

Differences vs. q_stage.py (LatticeTransFormer):
  1. nn.Embed(num_embeddings=2) -> num_embeddings=n_max+1   (softcore occupations)
  2. output is log psi, not psi                             (VMC needs log-amplitudes)
  3. flatten-pool -> sum over sites                          (extensive log psi; also
     keeps the ansatz size-transferable and translation-friendly on the ring)
  4. optional real-only output                               (Perron-Frobenius: the
     Bose-Hubbard ground state is nodeless, so phase == 0)

The model intentionally does not condition on Hamiltonian parameters.  Each
VMC run trains the ansatz for one fixed Hamiltonian, so the network weights
themselves learn that parameter point without an extra conditioning pathway.
"""
from typing import Sequence
import jax, jax.numpy as jnp
import flax.linen as nn


class ResidualSelfAttention(nn.Module):
    d_model: int
    n_heads: int
    mlp_dims: Sequence[int]
    ln: bool = True

    @nn.compact
    def __call__(self, x, *, train: bool):
        h = nn.LayerNorm()(x) if self.ln else x
        h = nn.SelfAttention(num_heads=self.n_heads,
                             kernel_init=nn.initializers.lecun_normal(),
                             dropout_rate=0.0,
                             deterministic=not train)(h)
        x = x + h
        h = nn.LayerNorm()(x) if self.ln else x
        for dim in self.mlp_dims:
            h = nn.Dense(dim)(h); h = nn.gelu(h)
        h = nn.Dense(self.d_model)(h)
        return x + h


class BosonTransFormer(nn.Module):
    """occ: int32[B,L] occupations 0..n_max

       params is retained for compatibility with existing VMC call sites but
       is intentionally unused by this fixed-Hamiltonian ansatz.

       returns log_psi: float32[B,2] = (log|psi|, arg psi)"""
    n_sites: int
    n_max: int = 6
    d_model: int = 32
    depth: int = 2
    n_heads: int = 4
    mlp_dims: Sequence[int] = (64,)
    complex_out: bool = False
    # Both real- and momentum-space inputs are DISCRETE integer occupations.
    # "continuous" only means a shared smooth feature map is used instead of
    # an embedding lookup; it does not make the physical configuration space
    # continuous.  Table embeddings are the safer default for fixed-N runs.
    embed_mode: str = "table"      # "table" | "continuous"
    reference: bool = False        # k-space: multiply in a Bogoliubov-like baseline

    @nn.compact
    def __call__(self, occ, params, *, train: bool = False):
        del params  # Kept only so existing model.apply(..., occ, lam) calls work.
        B, L = occ.shape
        assert L == self.n_sites, "Mismatch n_sites"

        if self.embed_mode == "table":
            occ_c = jnp.clip(occ, 0, self.n_max)
            tok = nn.Embed(num_embeddings=self.n_max + 1,
                           features=self.d_model)(occ_c)
        elif self.embed_mode == "continuous":
            # Smooth/shared encoding of the same integer n.  This can be useful
            # when transferring across particle numbers, but a fixed-N VMC run
            # does not require interpolation between occupations.
            nf = occ.astype(jnp.float32)
            scale = float(max(self.n_max, 1))
            feats = jnp.stack([nf / scale,
                               jnp.log1p(nf),
                               jnp.sqrt(nf),
                               (nf > 0).astype(jnp.float32)], axis=-1)
            tok = nn.Dense(self.d_model)(feats)
        else:
            raise ValueError(
                f"embed_mode must be 'table' or 'continuous', got {self.embed_mode!r}"
            )
        # Periodic sin/cos coordinates. NOTE: this gives the network a periodic
        # coordinate system, it does NOT make the ansatz translation-equivariant
        # -- shifting the occupations pairs them with different absolute position
        # vectors. Exact translation symmetry needs explicit symmetrisation
        # (or, in k-space, restricting to a fixed total-momentum sector).
        pos_i = jnp.arange(L)
        harmonics = jnp.arange(1, self.d_model // 2 + 1)
        ang = 2 * jnp.pi * pos_i[:, None] * harmonics[None, :] / L
        pos = jnp.concatenate([jnp.sin(ang), jnp.cos(ang)], axis=-1)[None]
        x = tok + pos

        for i in range(self.depth):
            x = ResidualSelfAttention(self.d_model, self.n_heads,
                                      self.mlp_dims)(x, train=train)

        # extensive pooling: log psi = sum_i f(x_i)
        h = nn.LayerNorm()(x)
        for dim in self.mlp_dims:
            h = nn.Dense(dim)(h); h = nn.gelu(h)
        # near-zero init => log psi ~ 0 at step 0 (uniform state), which keeps
        # the exp(log psi_y - log psi_x) ratios O(1) before any training
        h = nn.Dense(2, kernel_init=nn.initializers.normal(stddev=1e-2),
                     bias_init=nn.initializers.zeros)(h)      # (B,L,2)
        out = jnp.sum(h, axis=1)           # (B,2)
        if self.reference:
            # log psi_ref = -c * (number of bosons depleted out of k=0).
            # Anchors the ansatz near the condensate instead of the uniform
            # distribution over the Q=0 sector, where var(E_loc) is enormous.
            c = self.param('ref_depletion', lambda k: jnp.array(1.0, jnp.float32))
            depl = jnp.sum(occ[:, 1:].astype(jnp.float32), axis=1)
            out = out + jnp.stack([-c * depl, jnp.zeros_like(depl)], axis=1)
        if not self.complex_out:
            out = out.at[:, 1].set(0.0)
        return out


def make_logpsi(model, n_sites):
    """Returns log_psi(params, occ, lam) -> complex[B]."""
    def log_psi(p, occ, lam):
        o = model.apply(p, occ, lam, train=False)
        return o[:, 0] + 1j * o[:, 1]
    return log_psi
