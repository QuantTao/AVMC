"""Freeze the Phase IV held-out protocol (protocol.json) BEFORE any held-out model call.

    cd ~/Downloads/vmc_replay
    .venv/bin/python -m avmc_extension.phase4.src.protocol
"""
import json

from .common import EXT, P4, dump, sha_file


def main():
    tau = json.loads((P4 / "results" / "verifier_tau.json").read_text())
    sel = json.loads((P4 / "results" / "qualification_selection.json").read_text())
    from . import verifier as V
    from .agent import GOLD, LITERATURE, MAX_COMPLETION, MAX_PROMPT_TOKENS_EST, PROMPT_VERSION
    from .env import ACTIONS, BUDGET
    n_ep = sum(len(v) for v in sel["selected"].values()) * 2
    proto = dict(
        version="p4-protocol-1.0", status="PROPOSED, awaiting approval; no held-out model call has been made",
        system=dict(L=6, N=6, J=1.0, basis="position", chains=256),
        solvers={"A": "VMC-A resource-calibrated (A_calibrated preset)", "B": "VMC-B native defaults (B_native preset, high-U threshold 50)"},
        families={k: v for k, v in json.loads(json.dumps(__import__("avmc_extension.phase4.src.qualify", fromlist=["FAMILIES"]).FAMILIES)).items()},
        reserved_seed_candidates=[2203, 2311, 2417, 2521], development_seeds=[11, 23],
        qualification_selection=sel,
        episodes_per_policy=n_ep,
        matched_cases=[dict(family=f, seed=sd, solvers=["A", "B"]) for f, seeds in sel["selected"].items() for sd in seeds],
        excluded=dict(R9="no seed qualifies under both solvers. The collapse arises under A_cal only on 2521 and under B on 2203, 2311, 2417; "
                         "where it arises it either recovers without intervention (A 2521, B 2417), is not repairable (B 2203) or the N=5 control also fails (B 2311).",
                      F6="arises under both solvers on all four seeds, but the fixed policy recovers physically on all eight cases (SD normalization only slows "
                         "training at 256 chains), so it does not test intervention (Q4)."),
        case_start="Episode.start, then the fault history: train up to the family window, stopping at the first failed step (F3, F2, R9) "
                   "or after 60 steps (F6). The failed attempt stays in the public trace; history steps are charged to the 500-step budget.",
        random_policy_draws=3,
        policies=["fixed", "deterministic", "random", "proposer_critic"],
        random_policy_seeds="numpy default_rng(seed*100 + family_index*10 + solver_index*3 + draw), 3 draws per case",
        budget=dict(BUDGET, training_rounds=3, declaration_round=4, block_max=100,
                    accounting="every attempted optimizer step counts (history, discarded branches, restarts); validation steps are the verifier's; probes/estimates charged to audit_evals; sampler moves logged separately"),
        action_menu={k: dict(kind=v["kind"], args={a: (list(b) if isinstance(b, tuple) else b) for a, b in v["args"].items()},
                             native=v["native"]) for k, v in ACTIONS.items()},
        verifier=dict(version=V.VERSION, sha256=sha_file(P4 / "src" / "verifier.py"), params=dict(V.PARAMS, var_per_site_max=tau["chosen_tau"]),
                      calibration="results/verifier_calibration_summary.json"),
        private_criteria=dict(numerical="validity of the verifier's 40-step validation segment",
                              mechanism="family-specific (verifier.mechanism)", physical="validity and exact E_var < 0 (unit-filling bound) and no exact-energy rise > 0.005 L J",
                              converged_approx="physical and (E_var - E0)/(L J) <= 0.01", converged_high="<= 0.001",
                              primary_measure="continuous gap (E_var - E0)/(L J) and relative gap (E_var - E0)/|E0|"),
        diagnosis_gold={k: {m: sorted(v) for m, v in g.items()} for k, g in GOLD.items()},
        model=dict(env_var="VMC_MODEL", value="gpt-5.4-mini", prompt_version=PROMPT_VERSION, literature=str(LITERATURE.relative_to(EXT)),
                   literature_sha256=sha_file(LITERATURE), max_completion_tokens=MAX_COMPLETION, max_prompt_tokens_est=MAX_PROMPT_TOKENS_EST),
        api_budget=dict(calls_per_episode_max=8, main_episodes=n_ep, main_calls_max=8 * n_ep,
                        pilot_calls_max=8, total_calls_cap=8 * n_ep + 8,
                        tokens_max=dict(prompt=(8 * n_ep + 8) * MAX_PROMPT_TOKENS_EST, completion=(8 * n_ep + 8) * MAX_COMPLETION)),
        source_hashes={p: sha_file(P4 / "src" / p) for p in ("solver.py", "env.py", "verifier.py", "policies.py", "agent.py", "evaluate.py", "qualify.py", "stage5.py")},
    )
    dump(P4 / "protocol.json", proto)
    print(json.dumps(proto["api_budget"], indent=1))


if __name__ == "__main__":
    main()
