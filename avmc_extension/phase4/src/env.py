"""Stage 3: common, checkpointable adaptive-optimization environment for VMC-A and VMC-B.

One Episode wraps one Solver lineage (A or B) on one physical system. It exposes bounded, validated controls,
keeps a persistent learning-rate schedule (no reset at block boundaries: the Phase II bug), records every
attempted optimizer step against a hard budget, and hands the policy a TRAJECTORY summary, never ED data.

Action semantics are explicit (ACTIONS[...]["kind"]):
  evidence   gathers measurements, never changes weights, schedule or settings (charged to the audit budget)
  setting    changes optimizer / sampler settings; weights and target state unchanged
  train      runs optimizer steps (charged to the optimizer-step budget)
  state      rollback / reinitialization: replaces the weights (the discarded branch stays charged)
  target     changes the variational family (Mott reference): STATE-CHANGING, forces re-equilibration
  terminate  ends the episode with a declaration (judged separately by the verifier)
"""
from copy import deepcopy
from dataclasses import replace
import json
import math
import time
from pathlib import Path

import numpy as np

from .common import clean, dump, isfin, sha

BUDGET = dict(total_steps=500, block_max=100, decision_rounds=4, validation_steps=40, audit_evals=6)
MOTT_TRIAL_BOUND = 0.0          # unit-filling Fock state energy for N = L (public, exact)

# ---- control registry: bounds, kind, and whether each lineage supports it natively ------------------ #
ACTIONS = {
    "train":            dict(kind="train", args={"steps": (1, 100)}, native={"A": True, "B": True}),
    "set_lr":           dict(kind="setting", args={"peak": (1e-5, 0.1)}, native={"A": True, "B": True},
                             note="sets the effective peak and clears any persistent retry shrink (lr_scale -> 1)"),
    "set_schedule":     dict(kind="setting", args={"horizon": (20, 500), "restart": (0, 1)}, native={"A": False, "B": False},
                             note="horizon is native as the run length; extending/restarting mid-run is new in both"),
    "set_lr_floor":     dict(kind="setting", args={"floor": (0.0, 0.5)}, native={"A": False, "B": False}),
    "set_warmup":       dict(kind="setting", args={"steps": (0, 50)}, native={"A": False, "B": True}),
    "set_ridge":        dict(kind="setting", args={"shift": (0.0, 0.1), "abs_ridge": (0.0, 1e-2)}, native={"A": True, "B": "shift only"}),
    "set_solver":       dict(kind="setting", args={"solve": ("solve", "pinv")}, native={"A": True, "B": False}),
    "set_step_cap":     dict(kind="setting", args={"cap": (0.01, 10.0)}, native={"A": True, "B": True},
                             note="A: Phase II norm_cap; B: max_step_norm (natively only in large-U mode)"),
    "set_step_normalization": dict(kind="setting", args={"sd_floor": (0.0, 10.0)}, native={"A": True, "B": False},
                             note="divide the minSR direction by max(SD(E_loc), sd_floor); 0 switches it off"),
    "set_retry":        dict(kind="setting", args={"max_retries": (0, 5), "shrink": (0.05, 0.9)}, native={"A": False, "B": True}),
    "set_sampling":     dict(kind="setting", args={"chains": (32, 512), "sweeps": (1, 20), "p_local": (0.0, 1.0)},
                             native={"A": True, "B": True}, note="chain count changes trigger re-equilibration"),
    "reequilibrate":    dict(kind="evidence", args={"burn": (1, 200), "fresh_starts": (0, 1)}, native={"A": False, "B": False},
                             note="extra sampler moves at fixed weights; replaces the training chains (mixing control)"),
    "probe_batch":      dict(kind="evidence", args={}, native={"A": True, "B": False},
                             note="fresh independent batch at frozen weights: diversity, E_loc variance, metric spectrum"),
    "estimate_energy":  dict(kind="evidence", args={}, native={"A": True, "B": True}, note="fresh-chain MC estimate with SE"),
    "rollback":         dict(kind="state", args={"checkpoint": "id"}, native={"A": True, "B": False}),
    "reinitialize":     dict(kind="state", args={"seed_offset": (1, 99)}, native={"A": False, "B": False},
                             note="fresh weights (new init key); spent steps stay charged"),
    "set_mott_reference": dict(kind="target", args={"c": (0.0, 6.0)}, native={"A": False, "B": True},
                             note="changes the variational state family; re-equilibration enforced"),
    "declare":          dict(kind="terminate", args={"claim": ("converged", "physical_recovery", "numerical_recovery",
                                                                "unresolved", "abstain")}, native={"A": False, "B": False}),
}
SETTING_FIELDS = {"set_ridge": {"shift": "shift", "abs_ridge": "abs_ridge"}, "set_solver": {"solve": "solve"},
                  "set_step_cap": {"cap": "step_cap"}, "set_retry": {"max_retries": "max_retries", "shrink": "retry_shrink"},
                  "set_sampling": {"chains": "chains", "sweeps": "sweeps", "p_local": "p_local"}}


class ActionError(ValueError):
    pass


def validate(name, args):
    if name not in ACTIONS:
        raise ActionError(f"unknown action {name}")
    spec = ACTIONS[name]["args"]
    out = {}
    for k, v in (args or {}).items():
        if k not in spec:
            raise ActionError(f"{name}: unknown argument {k}")
        b = spec[k]
        if b == "id":
            out[k] = str(v)
        elif isinstance(b[0], str):
            if v not in b:
                raise ActionError(f"{name}.{k} must be one of {b}")
            out[k] = v
        else:
            if not isfin(v) or not (b[0] <= float(v) <= b[1]):
                raise ActionError(f"{name}.{k}={v} outside [{b[0]}, {b[1]}]")
            out[k] = int(v) if isinstance(b[0], int) and isinstance(b[1], int) else float(v)
    return out


# --------------------------------------------------------------------------- #
class Episode:
    """state-machine around Solver. All randomness is derived from (case seed, episode salt)."""

    def __init__(self, spec, folder, budget=None, salt=0, solver_cache=None):
        from .solver import Solver, resolve
        self.Solver, self.resolve = Solver, resolve
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.budget = dict(BUDGET, **(budget or {}))
        self.salt = salt
        self.cache = solver_cache if solver_cache is not None else {}
        self.spec0 = spec
        self.spec = spec
        self.sv = self._solver(spec)
        self.state = None
        self.used = dict(steps=0, attempted=0, rounds=0, audits=0, sampler_moves=0, wall=0.0)
        self.trace, self.events, self.ckpts = [], [], {}
        self.target_changes = []
        self.reinit_count = 0
        self.closed = False

    def _solver(self, spec):
        k = spec.key()
        if k not in self.cache:
            self.cache[k] = self.Solver(spec)
        return self.cache[k]

    def log(self, event, **kw):
        e = clean(dict(t=time.time(), event=event, used=dict(self.used), **kw))
        self.events.append(e)
        with (self.folder / "events.jsonl").open("a") as f:
            f.write(json.dumps(e) + "\n")
        return e

    # ------------------------------------------------------------------ #
    def start(self, n_history=0):
        """Initialize and (optionally) run the case history; history steps are charged to the episode budget."""
        self.state = self.sv.init_state()
        self.used["sampler_moves"] += self.spec.chains * self.spec.therm * self.spec.L
        self.checkpoint("init")
        if n_history:
            self._train(n_history, source="history")
        self.checkpoint("decision")
        return self.observe()

    def remaining(self):
        b, u = self.budget, self.used
        return dict(optimizer_steps=b["total_steps"] - b["validation_steps"] - u["attempted"],
                    decision_rounds=b["decision_rounds"] - u["rounds"], audit_evals=b["audit_evals"] - u["audits"],
                    validation_reserved=b["validation_steps"])

    def checkpoint(self, name=None):
        name = name or f"c{len(self.ckpts)}_s{self.state['step']}"
        st = dict(self.state)
        self.ckpts[name] = dict(state=deepcopy({k: v for k, v in st.items() if k != "params"}), params=st["params"],
                                spec=self.spec, step=st["step"], branch_attempts=self.used["attempted"])
        return name

    # ------------------------------------------------------------------ #
    def _train(self, n, source="policy"):
        rem = self.remaining()["optimizer_steps"] if source != "validation" else self.budget["validation_steps"]
        n = int(min(n, rem, self.budget["block_max"] if source == "policy" else n))
        if n <= 0:
            return dict(executed=0, reason="optimizer-step budget exhausted")
        t0 = time.perf_counter()
        st, rows, fail = self.sv.train(self.state, n)
        for r in rows:
            r["source"] = source
            r["branch"] = self.reinit_count
        self.trace += rows
        with (self.folder / "trace.jsonl").open("a") as f:
            for r in rows:
                f.write(json.dumps(clean(r)) + "\n")
        att = int(sum(r["attempts"] for r in rows))
        if source != "validation":
            self.used["attempted"] += len(rows)
        self.used["sampler_moves"] += len(rows) * self.spec.chains * self.spec.sweeps * self.spec.L
        self.used["wall"] += time.perf_counter() - t0
        self.state = st
        return dict(executed=len(rows), proposals=att, failure=fail)

    # ------------------------------------------------------------------ #
    def act(self, name, args=None):
        """Apply one validated action. Returns a public result dict. Invalid actions raise ActionError (no effect)."""
        if self.closed:
            raise ActionError("episode closed")
        a = validate(name, args)
        kind = ACTIONS[name]["kind"]
        native = ACTIONS[name]["native"][self.spec.version]
        res = dict(action=name, args=a, kind=kind, native_to_solver=native)
        if name == "train":
            res.update(self._train(a.get("steps", self.budget["block_max"])))
        elif name == "set_lr":
            self.state["sched"]["peak"] = a["peak"]
            res["cleared_retry_shrink"] = self.state["lr_scale"]
            self.state["lr_scale"] = 1.0          # the requested peak is the effective peak (clears B's persistent retry shrink)
        elif name == "set_schedule":
            sc = self.state["sched"]
            if a.get("restart"):
                sc["s0"] = self.state["step"]
            if "horizon" in a:
                sc["H"] = int(a["horizon"])
            res["schedule"] = dict(sc)
        elif name == "set_lr_floor":
            self.state["sched"]["floor"] = a["floor"]
        elif name == "set_warmup":
            self.state["sched"]["warmup"] = int(a["steps"])
            self.state["sched"]["warmup_active"] = int(a["steps"]) > 0
            self.state["sched"]["s0"] = self.state["step"] if a["steps"] else self.state["sched"]["s0"]
            res["note"] = "warmup ramps from the current step; the cosine phase restarts with it" if a["steps"] else ""
        elif name == "set_step_normalization":
            v = a["sd_floor"]
            res.update(self._switch(replace(self.spec, sd_normalize=(None if v == 0 else v))))
        elif name in SETTING_FIELDS:
            kw = {SETTING_FIELDS[name][k]: v for k, v in a.items()}
            if name == "set_ridge" and "shift" in kw and kw["shift"] > 0:
                kw["ridge_mode"] = "trace"       # a positive trace-relative shift (re)enables the trace ridge
            if name == "set_ridge" and "shift" in kw:
                # the shift the solver applies is the resolved one; set both raw and high-U value so it takes effect
                kw["high_u_shift"] = kw["shift"] if self.resolve(self.spec)["large_u"] else self.spec.high_u_shift
            new = replace(self.spec, **kw)
            res.update(self._switch(new, reequilibrate=("chains" in kw)))
        elif name == "reequilibrate":
            res.update(self._reequilibrate(a.get("burn", 50), bool(a.get("fresh_starts", 0))))
        elif name == "probe_batch":
            res.update(self._probe())
        elif name == "estimate_energy":
            res.update(self._estimate())
        elif name == "rollback":
            res.update(self._rollback(a["checkpoint"]))
        elif name == "reinitialize":
            res.update(self._reinit(int(a.get("seed_offset", 1))))
        elif name == "set_mott_reference":
            res.update(self._set_mott(a["c"]))
        elif name == "declare":
            self.closed = True
            res["claim"] = a["claim"]
        self.log("action", **res)
        return res

    def _switch(self, new, reequilibrate=False):
        old_sched, lr_scale = dict(self.state["sched"]), self.state["lr_scale"]
        self.spec = new
        self.sv = self._solver(new)
        x = self.state["x"]
        if x.shape[0] != new.chains:
            reps = int(math.ceil(new.chains / x.shape[0]))
            x = np.tile(np.asarray(x), (reps, 1))[:new.chains]
            self.state["x"] = self.sv.jnp.asarray(x)
        self.state["sched"], self.state["lr_scale"] = old_sched, lr_scale
        out = dict(spec_changes={k: v for k, v in new.to_json().items() if self.spec0.to_json().get(k) != v})
        if reequilibrate:
            out.update(self._reequilibrate(50, False))
        return out

    def _reequilibrate(self, burn, fresh):
        jax, s = self.sv.jax, self.spec
        key, k1, k2 = jax.random.split(self.state["key"], 3)
        x = self.state["x"]
        if fresh:
            idx = jax.random.randint(k1, (s.chains, s.N), 0, s.L)
            x = jax.nn.one_hot(idx, s.L, dtype=self.sv.jnp.int32).sum(axis=1)
        x, acc, st = self.sv.sampler(self.state["params"], x, self.sv.lam, k2, burn * s.L)
        self.state["x"], self.state["key"] = x, key
        self.used["sampler_moves"] += s.chains * burn * s.L
        return dict(reequilibrated=dict(burn_moves=burn * s.L, fresh_starts=fresh, **st,
                                        distinct_states=int(len(np.unique(np.asarray(x), axis=0)))))

    def _probe(self):
        if self.used["audits"] >= self.budget["audit_evals"]:
            return dict(refused="audit budget exhausted")
        self.used["audits"] += 1
        jax, s = self.sv.jax, self.spec
        k = jax.random.PRNGKey(9_000_000 + 1000 * self.salt + self.used["audits"])
        k1, k2 = jax.random.split(k)
        idx = jax.random.randint(k1, (s.chains, s.N), 0, s.L)
        x = jax.nn.one_hot(idx, s.L, dtype=self.sv.jnp.int32).sum(axis=1)
        x, acc, st = self.sv.sampler(self.state["params"], x, self.sv.lam, k2, s.therm * s.L)
        e = self.sv.e_loc(self.state["params"], x, self.sv.lam)
        d = self.sv._diagnostics(self.state["params"], x, e)
        ev = np.asarray(e)
        return dict(probe=clean(dict(distinct_states=int(len(np.unique(np.asarray(x), axis=0))), energy_batch=float(ev.mean()),
                                     eloc_variance=float(ev.var()), **st, **{k: d[k] for k in ("metric_rank", "cond_T_plus_ridge",
                                                                                          "metric_trace", "rhs_norm")})))

    def _estimate(self, length_factor=1, charge=True):
        from .evaluate import mc_eval
        if charge:
            if self.used["audits"] >= self.budget["audit_evals"]:
                return dict(refused="audit budget exhausted")
            self.used["audits"] += 1
        seed = int(sha(f"{self.folder}|{self.used['audits']}|{length_factor}".encode())[:6], 16)
        return dict(estimate=mc_eval(self.sv, self.state["params"], seed, length_factor=length_factor))

    def _rollback(self, name):
        if name not in self.ckpts:
            raise ActionError(f"unknown checkpoint {name}; available {list(self.ckpts)}")
        c = self.ckpts[name]
        self.spec = c["spec"]
        self.sv = self._solver(self.spec)
        st = deepcopy(c["state"])
        st["params"] = c["params"]
        st["key"] = self.sv.jax.random.fold_in(self.state["key"], 17)     # fresh randomness for the new branch
        self.state = st
        self.reinit_count += 1
        return dict(rolled_back_to=name, step=st["step"], discarded_steps_remain_charged=True)

    def _reinit(self, off):
        new = replace(self.spec, seed=self.spec0.seed * 1000 + off)
        sched = dict(self.state["sched"])
        sv = self._solver(new)
        st = sv.init_state()
        st["sched"] = dict(sched, s0=0)
        st["step"] = 0
        self.spec, self.sv, self.state = new, sv, st
        self.used["sampler_moves"] += new.chains * new.therm * new.L
        self.reinit_count += 1
        self.checkpoint(f"reinit{self.reinit_count}")
        return dict(reinitialized=True, new_init_seed=new.seed, schedule="restarted at 0 with the current peak/horizon/floor")

    def _set_mott(self, c):
        old = self.sv.eff["mott_ref"]
        new = replace(self.spec, mott_ref=float(c))
        self.target_changes.append(dict(step=self.state["step"], old=old, new=float(c)))
        out = self._switch(new)
        out.update(self._reequilibrate(self.spec.therm, False))
        out["state_changing"] = f"variational family changed: Mott reference c {old:.4f} -> {c:.4f}; chains re-equilibrated"
        return out

    # ------------------------------------------------------------------ #
    def observe(self, window=None):
        """PUBLIC observation: trajectory summaries, settings, remaining resources. No ED / private data."""
        tr = [r for r in self.trace if r.get("branch", 0) == self.reinit_count] or self.trace
        out = dict(system=dict(L=self.spec.L, N=self.spec.N, J=self.spec.J, U=self.spec.U, hilbert_dim=None,
                               public_trial_bound=MOTT_TRIAL_BOUND if self.spec.N == self.spec.L else None,
                               rigorous_lower_bound=-2.0 * abs(self.spec.J) * self.spec.N),
                   solver=dict(version=self.spec.version, effective=clean(self.sv.eff), schedule=clean(self.state["sched"]),
                               lr_scale=self.state["lr_scale"], chains=self.spec.chains, sweeps=self.spec.sweeps,
                               shift=self.spec.shift, abs_ridge=self.spec.abs_ridge, solve=self.spec.solve,
                               max_retries=self.spec.max_retries, step=self.state["step"], ridge_mode=self.spec.ridge_mode,
                               sd_normalize=self.spec.sd_normalize, step_cap=self.sv.eff["cap"], p_local=self.spec.p_local,
                               next_lr=self.sv.lr_at(self.state["step"], self.state)),
                   remaining=self.remaining(), checkpoints=list(self.ckpts), target_changes=self.target_changes,
                   trajectory=summarize(tr, window))
        return clean(out)


def _arr(rows, k):
    return np.array([float(r[k]) if isfin(r.get(k)) else np.nan for r in rows], float)


def summarize(rows, window=None, blocks=4):
    """Trajectory summary: per segment statistics + last-step snapshot. Works on any list of step rows."""
    if not rows:
        return dict(steps=0)
    window = window or len(rows)
    rows = rows[-window:]
    segs = np.array_split(np.arange(len(rows)), min(blocks, len(rows)))
    seg_out = []
    for idx in segs:
        rr = [rows[i] for i in idx]
        E, V = _arr(rr, "energy"), _arr(rr, "variance")
        seg_out.append(clean(dict(
            steps=f"{rr[0]['step']}-{rr[-1]['step']}", attempted=len(rr), accepted=int(sum(r["accepted"] for r in rr)),
            retries=int(sum(r["attempts"] - 1 for r in rr)), energy_mean=np.nanmean(E), energy_sd=np.nanstd(E),
            eloc_variance_mean=np.nanmean(V), lr_applied_mean=np.nanmean(_arr(rr, "lr_applied")),
            lr_applied_last=_arr(rr, "lr_applied")[-1], zero_info_fraction=float(np.mean([r["zero_info"] for r in rr])),
            distinct_mean=np.nanmean(_arr(rr, "distinct_states")), distinct_min=np.nanmin(_arr(rr, "distinct_states")),
            acceptance_reported=np.nanmean(_arr(rr, "acceptance_reported")), moved_fraction=np.nanmean(_arr(rr, "moved_fraction")),
            chains_changed=np.nanmean(_arr(rr, "chains_changed_fraction")),
            double_occ_batch=np.nanmean(_arr(rr, "double_occ_batch")), unit_filling_batch=np.nanmean(_arr(rr, "unit_filling_batch")),
            raw_update_mean=np.nanmean(_arr(rr, "raw_update_norm")), applied_update_mean=np.nanmean(_arr(rr, "applied_update_norm")),
            cap_active_fraction=float(np.mean([isfin(r.get("cap_scale")) and r["cap_scale"] < 0.999 for r in rr])),
            cond_median=np.nanmedian(_arr(rr, "cond_T_plus_ridge")), rank_min=np.nanmin(_arr(rr, "metric_rank")),
            param_norm_last=_arr(rr, "param_norm")[-1])))
    E = _arr(rows, "energy")
    n = len(E)
    k = max(1, min(20, n // 3))
    trend = dict(first_mean=np.nanmean(E[:k]), last_mean=np.nanmean(E[-k:]),
                 slope_per_100=(float(np.polyfit(np.arange(n), np.nan_to_num(E, nan=np.nanmean(E)), 1)[0] * 100) if n > 2 else None),
                 best_batch_energy=np.nanmin(E))
    last = {k2: rows[-1].get(k2) for k2 in ("step", "energy", "variance", "lr_applied", "distinct_states", "acceptance_reported",
                                             "moved_fraction", "zero_info", "metric_rank", "cond_T_plus_ridge", "ridge_effective",
                                             "raw_update_norm", "applied_update_norm", "cap_scale", "attempts", "accepted", "param_norm")}
    fails = [r["step"] for r in rows if not r["accepted"]]
    return clean(dict(steps=n, segments=seg_out, energy_trend=trend, last_step=last, failed_steps=fails,
                      nonfinite_energy_steps=int(np.isnan(E).sum())))
