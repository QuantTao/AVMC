"""Alternative ansatzes with the BosonTransFormer call signature (occ, params) -> (B, 2) [log|psi|, phase=0].

mlp     : attention-free baseline. Table embedding (same as historical) + flattened per-site tokens -> 2-layer
          GELU MLP -> scalar log psi. Widths chosen so the parameter count is close to the historical 11,258.
jastrow : physically motivated reference ansatz (Gutzwiller + translation-invariant density Jastrow):
          log psi = sum_i g[n_i] + sum_{i<j} W[d_ij] n_i n_j, d_ij = ring distance. Exactly translation invariant.
"""
import jax.numpy as jnp
import flax.linen as nn


def build_alt(arch, c):
    L, N = c.sites, c.particles

    class MLP(nn.Module):
        @nn.compact
        def __call__(self, occ, params, *, train=False):
            del params, train
            tok = nn.Embed(N + 1, 8)(jnp.clip(occ, 0, N))          # (B, L, 8)
            h = tok.reshape(occ.shape[0], -1)
            hidden = max(8, int(11258 / (L * 8 + 64)))              # ~parameter matched
            h = nn.gelu(nn.Dense(hidden)(h))
            h = nn.gelu(nn.Dense(64)(h))
            a = nn.Dense(1, kernel_init=nn.initializers.normal(c.out_init_std), bias_init=nn.initializers.zeros)(h)[:, 0]
            return jnp.stack([a, jnp.zeros_like(a)], axis=1)

    class Jastrow(nn.Module):
        @nn.compact
        def __call__(self, occ, params, *, train=False):
            del params, train
            n = occ.astype(jnp.float32)
            g = self.param("gutzwiller", nn.initializers.zeros, (N + 1,))
            dmax = L // 2
            w = self.param("jastrow", nn.initializers.zeros, (dmax + 1,))
            i = jnp.arange(L)
            d = jnp.minimum(jnp.abs(i[:, None] - i[None, :]), L - jnp.abs(i[:, None] - i[None, :]))
            Wm = w[d] * (1 - jnp.eye(L))
            a = jnp.sum(g[jnp.clip(occ, 0, N)], axis=1) + 0.5 * jnp.einsum("bi,ij,bj->b", n, Wm, n)
            return jnp.stack([a, jnp.zeros_like(a)], axis=1)

    if arch == "mlp":
        return MLP()
    if arch == "jastrow":
        return Jastrow()
    raise ValueError(arch)
