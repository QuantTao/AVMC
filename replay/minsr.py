"""Instrumented minSR for the replay adapter. The pinned August source stays in solver/."""
import jax
from jax import numpy as jnp
from jax.flatten_util import ravel_pytree


def make_step(wave, lam, shift, complex_output, ridge_batch_size=None,
              absolute_ridge_floor=0., energy_sd_floor=None):
    """The two archive equations, with measurements before any replacement of nonfinite values.

    Uniform rows reproduce the sampled equations. The optional weighted path uses Born
    probabilities over enumerated configurations and a matched ridge normalization.
    """
    def derivatives(params, x, component):
        def scalar(p, state, condition):
            return component(wave(p, state[None], condition[None])[0])
        tree = jax.vmap(jax.grad(scalar), in_axes=(None, 0, 0))(params, x, lam)
        return jnp.concatenate([a.reshape(len(x), -1) for a in jax.tree.leaves(tree)], axis=1)

    @jax.jit
    def step(params, x, lr, energy, weights=None):
        n = len(x)

        def center(a):
            if weights is None:
                return (a - a.mean(axis=0)) / jnp.sqrt(n)
            w = weights.reshape((n,) + (1,) * (a.ndim - 1))
            return (a - (w * a).sum(axis=0)) * jnp.sqrt(w)

        tangent = center(derivatives(params, x, jnp.real))
        target = center(energy)
        if complex_output:
            tangent = jnp.concatenate([tangent, center(derivatives(params, x, jnp.imag))])
            target = jnp.concatenate([target.real, target.imag])
        else:
            target = target.real
        metric = tangent @ tangent.T
        trace = jnp.trace(metric)
        divisor = (ridge_batch_size or n) * (2 if complex_output else 1)
        ridge = shift * (trace / divisor + (1e-12 if complex_output else 0.0))
        if absolute_ridge_floor:
            ridge = jnp.maximum(ridge, absolute_ridge_floor)
        dual = jnp.linalg.solve(metric + ridge * jnp.eye(len(metric), dtype=metric.dtype), target)
        direction = tangent.T @ dual
        if energy_sd_floor is not None:
            if weights is not None:
                raise ValueError("Energy-SD repair is defined for the sampled position replay.")
            direction = direction / jnp.maximum(jnp.std(energy), energy_sd_floor)
        norm = jnp.linalg.norm(direction)
        scale = jnp.minimum(1.0, 1.0 / (lr * norm + 1e-12)) if complex_output else 1.0
        delta = -lr * (direction * scale)
        flat, unpack = ravel_pytree(params)
        candidate = flat + delta
        metrics = dict(direction_norm=norm, raw_update_norm=lr * norm,
                       applied_update_norm=jnp.linalg.norm(delta), metric_trace=trace, ridge=ridge,
                       rhs_norm=jnp.linalg.norm(target), nonfinite_local=(~jnp.isfinite(energy)).sum(),
                       nonfinite_solve=(~jnp.isfinite(dual)).sum(),
                       nonfinite_direction=(~jnp.isfinite(direction)).sum(),
                       nonfinite_weights=(~jnp.isfinite(candidate)).sum())
        return unpack(candidate), metrics
    return step
