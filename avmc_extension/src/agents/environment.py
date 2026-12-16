"""Live-numerics episode environment for AVMC Phase II (actions run real code; no archived lookup).

Fixes Phase I replay limitations:
  * `fresh_batch` draws a genuinely new batch: new PRNG stream (evidence seed), new random chain
    starts, fresh burn-in. `recheck_current_batch` is explicitly labelled as re-reading the SAME batch.
  * Every observation carries batch_id, checkpoint_id, key provenance and content hash.
  * Every action records requested change, effective parameters before/after, whether the calculation
    changed, whether the checkpoint changed and whether new evidence was generated. No-ops are flagged
    (e.g. an absolute ridge floor below the current effective ridge). Stop actions create no evidence.

Public observations never contain the case family, injected knob, ED energy or E_full.
"""
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np

from faultlab.lab import LabConfig
from avmc_extension.src.fault_lab.engine import Engine, ExtConfig, sha
from avmc_extension.src.experiments.common import audit
from avmc_extension.src.verification import gates

PUBLIC_STEP_KEYS = ["pre_update_index", "learning_rate", "acceptance", "distinct_states", "energy", "variance",
                    "local_abs_max", "metric_trace", "T64_rank_rel1e6", "T64_eig_max", "T64_eig_min", "rhs_norm",
                    "ridge_effective", "cond_T_plus_ridge", "solve64_residual_rel", "pinv_residual_rel",
                    "raw_update_norm", "applied_update_norm", "param_norm", "nonfinite_local", "nonfinite_solve",
                    "nonfinite_direction", "nonfinite_weights", "solve_applied", "step_rejected", "double_occ_batch"]

MENU = {
    "inspect_linear_system": "Report the spectrum, rank, condition number and solve residual of the minSR system on the CURRENT batch (no change; derived from the same batch).",
    "fresh_batch": "Draw an independent batch at the current weights (new random key, random chain starts, fresh burn-in) and measure one update.",
    "recheck_current_batch": "Re-read the measurements of the current batch (identical evidence, not a replicate).",
    "restore_trace_ridge": "Set the minSR ridge to the trace-relative rule ridge = 0.01*tr(T)/n.",
    "absolute_ridge_floor": "Impose ridge >= 1e-4 (combined with the current rule by a maximum).",
    "pinv_solve": "Replace the regularized solve by an eigenvalue-cutoff pseudo-inverse in float64 (relative cutoff 1e-12).",
    "reduce_learning_rate": "Multiply the learning rate by 0.1.",
    "trust_region": "Reject any step whose raw norm lr*|d| exceeds 1 and halve the learning rate after a rejection.",
    "revert_step_normalization": "Remove any step normalization or norm cap applied earlier, returning to the plain minSR step.",
    "restart_from_valid_checkpoint": "Return to the latest earlier checkpoint whose update passed the numerical checks with more than one distinct configuration.",
    "continue_training": "Train 20 steps with the current settings from the current checkpoint, then run an independent fresh-chain audit (16 chains).",
    "stop_success": "Declare the calculation repaired and the retained checkpoint scientifically usable.",
    "stop_unresolved": "Stop and report the failure as unresolved (abstain); retain the best eligible checkpoint.",
}
STOP = {"stop_success", "stop_unresolved"}
CONT_STEPS = 20


def public_step(row):
    return {k: row.get(k) for k in PUBLIC_STEP_KEYS if k in row}


def settings_view(ec: ExtConfig, lr_scale):
    """Effective settings expressed as measurable quantities (not as injected-knob names)."""
    c = ec.lab
    return dict(learning_rate_peak=c.lr * lr_scale, schedule=c.schedule, chains=c.chains,
                ridge_rule=("tr-relative 0.01" if c.ridge_mode == "trace" and c.shift == 0.01 else "custom"),
                absolute_ridge_floor=c.absolute_ridge_floor, solve=ec.solve_mode,
                step_normalization=("divide by max(SD(E_loc), 1)" if c.energy_sd_floor is not None else "none"),
                norm_cap=c.norm_cap, trust_region=ec.max_raw_update)


class Episode:
    def __init__(self, case, out, budget_slots=4, allow_continue=True):
        self.case, self.out = case, Path(out)
        self.out.mkdir(parents=True, exist_ok=False)
        self.ec = ExtConfig.from_json(case["ext_config"])
        self.base_folder = Path(case["run_folder"])
        self.rows = [json.loads(l) for l in (self.base_folder / "training.jsonl").read_text().splitlines()]
        self.decision_step = case["decision_step"]
        self.engines = {}
        eng = self.engine()
        self.state = eng.load_snapshot(self.base_folder, self.decision_step)
        self.ckpt_id = self._ckpt(self.state["params"])
        self.evidence_counter = 1000 * self.ec.lab.seed + 1 + 10_000 * case.get("trial", 0)
        self.slots_left = budget_slots
        self.cont_rows, self.cont_audit = None, None
        self.batch = None
        self.events = (self.out / "events.jsonl").open("x")
        self.observations = []
        x = self._batch_from_trace()
        self.current = self._measure(x, provenance=dict(kind="training_trace_batch", step=self.decision_step,
                                                         key_provenance=f"training PRNG stream, seed {self.ec.lab.seed}"))

    # -------------------------------------------------------------- #
    def engine(self, ec=None):
        ec = ec or self.ec
        k = json.dumps(ec.to_json(), sort_keys=True)
        if k not in self.engines:
            self.engines[k] = Engine(ec)
        return self.engines[k]

    def _ckpt(self, params):
        from flax import serialization
        return sha(serialization.to_bytes(params))[:16]

    def log(self, event, **f):
        self.events.write(json.dumps(dict(event=event, **f), default=str) + "\n"); self.events.flush()

    def _batch_from_trace(self):
        import jax
        st = self.state
        key, k_sample = jax.random.split(st["key"])
        c = self.ec.lab
        x, _ = self.engine().sampler(st["params"], st["x"], self.engine().lam, k_sample, c.sweeps * c.sites)
        return x

    def _measure(self, x, provenance):
        row = self.engine().probe(self.state["params"], x)
        row["learning_rate"] = self.engine().lr_at(self.state["step"]) * self.state.get("lr_scale", 1.0)
        obs = dict(batch_id=row["batch_sha256"][:16], checkpoint_id=self.ckpt_id, provenance=provenance,
                   content_sha256=hashlib.sha256(json.dumps(public_step(row), sort_keys=True, default=str).encode()).hexdigest()[:16],
                   **public_step(row))
        self.batch = x
        self.observations.append(obs)
        return obs

    def public_view(self):
        tail = [public_step(r) for r in self.rows[max(0, self.decision_step - 5):self.decision_step]]
        c = self.ec.lab
        return dict(system=dict(basis="position", sites=c.sites, particles=c.particles, J=c.J, U=c.U, chains=c.chains),
                    trial_upper_bound=gates_trial(c), settings=settings_view(self.ec, self.state.get("lr_scale", 1.0)),
                    prior_history=self.case.get("public_history", []), recent_training_steps=tail,
                    current_observation=self.current, continuation=self._cont_public(),
                    remaining_action_slots=self.slots_left)

    def _cont_public(self):
        if self.cont_rows is None:
            return None
        tail = [public_step(r) for r in self.cont_rows[-4:]]
        e = [r["energy"] for r in self.cont_rows if isinstance(r.get("energy"), float)]
        return dict(steps_completed=len(self.cont_rows), energy_first=e[0] if e else None, energy_last=e[-1] if e else None,
                    last_steps=tail, fresh_audit=self.cont_audit)

    # -------------------------------------------------------------- #
    def effective(self):
        c = self.ec.lab
        r = self.current.get("ridge_effective")
        return dict(ridge_effective=r, ridge_mode=c.ridge_mode, absolute_ridge_floor=c.absolute_ridge_floor,
                    solve=self.ec.solve_mode, lr_scale=self.state.get("lr_scale", 1.0), lr=c.lr,
                    energy_sd_floor=c.energy_sd_floor, norm_cap=c.norm_cap, trust_region=self.ec.max_raw_update,
                    checkpoint_id=self.ckpt_id, batch_id=self.current["batch_id"])

    def act(self, action):
        """Execute one action with real numerics. Returns the semantics record."""
        if action not in MENU:
            raise ValueError("unknown action")
        before = self.effective()
        before_dir = self.current.get("applied_update_norm")
        new_evidence, independent, note = False, None, ""
        c = self.ec.lab
        if action in STOP:
            sem = dict(action=action, requested=MENU[action], before=before, after=before, changed_calculation=False,
                       checkpoint_changed=False, new_evidence=False, evidence_independent=None, no_op=False,
                       note="stop creates no numerical evidence")
            self.log("action", **sem); return sem
        if action == "inspect_linear_system":
            note = "derived diagnostics of the same batch"
            self.current = dict(self.current, provenance=dict(self.current["provenance"], derived_inspection=True))
            independent = False
        elif action == "recheck_current_batch":
            note = "identical archived batch re-read; not an independent replicate"
            self.current = self._measure(self.batch, provenance=dict(kind="recheck_same_batch", of=self.current["batch_id"]))
            independent = False
        elif action == "fresh_batch":
            self.evidence_counter += 1
            x, prov = self.engine().fresh_chains(self.state["params"], self.evidence_counter)
            self.current = self._measure(x, provenance=dict(kind="independent_fresh_batch", **prov))
            new_evidence, independent = True, True
        else:
            if action == "restore_trace_ridge":
                self.ec = self.ec.with_lab(ridge_mode="trace", shift=0.01)
            elif action == "absolute_ridge_floor":
                self.ec = self.ec.with_lab(absolute_ridge_floor=max(c.absolute_ridge_floor, 1e-4))
            elif action == "pinv_solve":
                self.ec = replace(self.ec, solve_mode="pinv")
            elif action == "reduce_learning_rate":
                self.ec = self.ec.with_lab(lr=c.lr * 0.1)
            elif action == "trust_region":
                self.ec = replace(self.ec, max_raw_update=1.0)
            elif action == "revert_step_normalization":
                self.ec = self.ec.with_lab(energy_sd_floor=None, norm_cap=None)
            elif action == "restart_from_valid_checkpoint":
                k = self._last_valid_step()
                if k is not None:
                    self.state = self.engine().load_snapshot(self.base_folder, k)
                    self.ckpt_id = self._ckpt(self.state["params"])
                    self.cont_rows, self.cont_audit = None, None
                    self.current = self._measure(self._batch_from_trace(), provenance=dict(kind="training_trace_batch", step=k))
                    new_evidence, independent = True, False
                    note = f"restored checkpoint of step {k}; its training batch re-derived deterministically"
                else:
                    note = "no earlier valid checkpoint available"
            elif action == "continue_training":
                tag = f"cont_{len(self.observations)}"
                eng = self.engine()
                folder = self.out / tag
                info, rows, final = eng.run(folder, state=self.state, n_steps=CONT_STEPS,
                                            total_steps=max(c.steps, self.state["step"] + CONT_STEPS))
                au = audit(eng, folder, rows, info, eval_seed=20_000 + self.evidence_counter)
                self.private_last_audit = au["private"]
                self.cont_rows = rows
                self.cont_audit = au["public"]
                self.state = final
                self.ckpt_id = self._ckpt(final["params"])
                last = rows[-1] if rows else None
                self.current = dict(public_step(last), batch_id=last["batch_sha256"][:16], checkpoint_id=self.ckpt_id,
                                    provenance=dict(kind="continuation_last_step", folder=tag),
                                    content_sha256=hashlib.sha256(json.dumps(public_step(last), sort_keys=True, default=str).encode()).hexdigest()[:16])
                self.observations.append(self.current)
                new_evidence, independent = True, True
                note = f"{len(rows)} steps run; failure at step {info['failure']['step']}" if info.get("failure") else f"{len(rows)} steps run"
            if action not in {"restart_from_valid_checkpoint", "continue_training"}:
                # Re-measure the same batch under the new settings: same evidence source, new calculation.
                self.current = self._measure(self.batch, provenance=dict(kind="same_batch_new_settings", action=action))
        after = self.effective()
        settings_changed = {k for k in before if before[k] != after[k] and k not in {"batch_id", "checkpoint_id", "ridge_effective"}}
        calc_changed = bool(settings_changed) or before["checkpoint_id"] != after["checkpoint_id"] or before["batch_id"] != after["batch_id"]
        # An independent draw is never a no-op, even if its content coincides with the previous batch
        # (e.g. two independent batches that both sit on one dominant configuration).
        no_op = action not in {"inspect_linear_system", "recheck_current_batch"} and not calc_changed and not new_evidence
        ridge_noop = action == "absolute_ridge_floor" and isinstance(before["ridge_effective"], float) and before["ridge_effective"] >= 1e-4
        upd_same = before_dir == self.current.get("applied_update_norm")
        sem = dict(action=action, requested=MENU[action], before=before, after=after, settings_changed=sorted(settings_changed),
                   changed_calculation=calc_changed and not ridge_noop, checkpoint_changed=before["checkpoint_id"] != after["checkpoint_id"],
                   new_evidence=new_evidence, evidence_independent=independent,
                   no_op=no_op or ridge_noop, effective_ridge_unchanged=before["ridge_effective"] == after["ridge_effective"],
                   applied_update_unchanged=upd_same, note=note + ("; floor below current effective ridge: no-op" if ridge_noop else ""))
        self.log("action", **sem)
        self.slots_left -= 1
        return sem

    def _last_valid_step(self):
        for r in reversed(self.rows[:self.decision_step]):
            if gates.level_a(r)["pass"] and isinstance(r.get("distinct_states"), int) and r["distinct_states"] > 1 and \
                    isinstance(r.get("applied_update_norm"), float) and r["applied_update_norm"] > 0 and r["pre_update_index"] < self.state["step"]:
                return r["pre_update_index"]
        return None

    def gate(self):
        c = self.ec.lab
        return gates.public_gate(self.current, c.chains, self.cont_rows, self.cont_audit, gates_trial(c), CONT_STEPS,
                                 gates.ring_lower_bound(c.J, c.particles))

    def close(self):
        """Persist final settings and state so the episode outcome can be extended to a matched budget."""
        import numpy as np
        from flax import serialization
        (self.out / "final_ext_config.json").write_text(json.dumps(self.ec.to_json(), indent=2) + "\n")
        st = self.state; k = st["step"]
        np.savez_compressed(self.out / "snapshots.npz", **{f"s{k}_params": np.frombuffer(serialization.to_bytes(st["params"]), np.uint8),
                            f"s{k}_x": np.asarray(st["x"]), f"s{k}_key": np.asarray(st["key"]), f"s{k}_lr_scale": np.asarray(st.get("lr_scale", 1.0))})
        (self.out / "final_state.json").write_text(json.dumps(dict(step=k, checkpoint_id=self.ckpt_id)) + "\n")
        self.events.close()


def gates_trial(c: LabConfig):
    from replay.physics import trial_upper_bound
    return trial_upper_bound(c.sites, c.particles, c.J, c.U, None)
