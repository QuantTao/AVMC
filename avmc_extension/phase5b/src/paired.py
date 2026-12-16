"""Phase V-B paired-agent entry point: start every arm from the SAVED faulted checkpoint (decision.npz), not a replay.

start_from_checkpoint(case, folder, src) is what both model arms call in place of phase4 stage5.start_episode. It
  * loads decision.npz (agent start state) and init.npz (pre-fault state, the 'init' rollback target) from `src`
    (an arm's own copy of checkpoints/<case>),
  * restores the public history (trace), resource counters and checkpoint names from episode_meta.json, so the first
    public observation is the one the qualification produced,
  * writes events/checkpoints only inside the arm's `folder`,
  * seeds fresh-chain evidence/verifier streams from ONE shared per-case string (episode_meta.folder_for_seeding), so
    the two arms see identical evidence streams for identical requests.
dry_run_round1(case, arm) runs the UNCHANGED Phase IV episode loop up to the first proposer request with the network
blocked (urlopen raises before anything is sent; nothing is ledgered) and returns the exact request it would send.
"""
import json
import os
import shutil
import urllib.request
from copy import deepcopy
from pathlib import Path

import numpy as np

from avmc_extension.phase4.src.common import clean, sha, sha_file

P5B = Path(__file__).resolve().parents[1]
CK = P5B / "checkpoints"
RUNS = P5B / "runs"
CK_FILES = ("decision.npz", "init.npz", "episode_meta.json")


def episode_class():
    from avmc_extension.phase4.src.env import Episode

    class PairedEpisode(Episode):
        seed_folder = None

        def _estimate(self, length_factor=1, charge=True):
            real = self.folder
            self.folder = self.seed_folder or real
            try:
                return super()._estimate(length_factor, charge)
            finally:
                self.folder = real

    return PairedEpisode


def start_from_checkpoint(case, folder, src=None):
    from avmc_extension.phase4.src.common import num
    from avmc_extension.phase4.src.solver import Spec
    from flax import serialization
    from avmc_extension.phase5b.src.q5b import canon_sha
    src = Path(src or CK / case)
    folder = Path(folder)
    if folder.exists():
        shutil.rmtree(folder)
    meta = json.loads((src / "episode_meta.json").read_text())
    sp = Spec.from_json({k: v for k, v in meta["spec"].items()})
    ep = episode_class()(sp, folder, salt=meta["salt"])
    ep.seed_folder = Path(meta["folder_for_seeding"])
    for name in meta["checkpoint_names"]:
        ld = ep.sv.load(src / f"{name}.npz")
        raw = serialization.msgpack_restore(np.load(src / f"{name}.npz")["params"].tobytes())
        if canon_sha(raw) != canon_sha(ld["params"]):
            raise RuntimeError(f"{case}/{name}: restored parameters differ from the stored bytes")
        st = {k: ld[k] for k in ("params", "x", "key", "step", "lr_scale", "sched")}
        ep.ckpts[name] = dict(state=deepcopy({k: v for k, v in st.items() if k != "params"}), params=st["params"], spec=sp,
                              step=st["step"], branch_attempts=meta["used"]["attempted"])
    dec = ep.ckpts["decision"]
    ep.state = dict(deepcopy(dec["state"]), params=dec["params"])
    ep.trace = [{k: num(v) for k, v in r.items()} for r in meta["trace"]]
    ep.used = dict(meta["used"])
    ep.reinit_count = meta["reinit_count"]
    ep.target_changes = list(meta["target_changes"])
    return ep


class DryRunStop(BaseException):
    """BaseException on purpose: the Phase IV/V call wrappers only catch Exception, so nothing is ledgered."""


def dry_run_round1(case, arm):
    from avmc_extension.phase4.src import agent as AG
    from avmc_extension.phase4.src import stage5 as S5
    from avmc_extension.phase5.src import p5
    base = RUNS / "dryrun" / arm
    cpy = base / "checkpoint_copies" / case
    if cpy.exists():
        shutil.rmtree(cpy)
    cpy.mkdir(parents=True)
    for f in CK_FILES:
        shutil.copy2(CK / case / f, cpy / f)
    copy_sha = {f: sha_file(cpy / f) for f in CK_FILES}
    ledgers = [p5.LEDGER, AG.LEDGER]
    before = {str(p): (sha_file(p) if p.exists() else None) for p in ledgers}
    ep = start_from_checkpoint(case, base / "episodes" / case, src=cpy)
    captured, net = {}, {"n": 0}

    def blocked(req, *a, **k):
        captured["blocked"] = captured.get("blocked", 0) + 1    # built, never opened: nothing leaves the machine
        captured["url"] = req.full_url
        captured["body"] = json.loads(req.data.decode())
        raise DryRunStop()

    saved = dict(urlopen=urllib.request.urlopen, call=AG.call, start=S5.start_episode, cap=p5.CAP, key=os.environ.get("OPENAI_API_KEY"),
                 model=os.environ.get("VMC_MODEL"))
    urllib.request.urlopen = blocked
    os.environ["OPENAI_API_KEY"] = "dry-run-no-network"
    os.environ.pop("VMC_MODEL", None)
    S5.start_episode = lambda *a, **k: ep
    if arm == "astra":
        AG.call = p5.p5_call
        p5.CAP = 10 ** 6            # in-process only: the cap check would refuse before the (blocked) request is built
    f, v, s = case.split("_")[0], case.split("_")[1], int(case.split("_s")[1])
    try:
        S5.run_agent_episode(f, s, v, base / "episodes" / case)
    except DryRunStop:
        pass
    finally:
        urllib.request.urlopen, AG.call, S5.start_episode, p5.CAP = saved["urlopen"], saved["call"], saved["start"], saved["cap"]
        for k, val in (("OPENAI_API_KEY", saved["key"]), ("VMC_MODEL", saved["model"])):
            if val is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = val
    body = captured["body"]
    user = body["messages"][1]["content"]
    data = json.loads(user)["data"]
    after = {str(p): (sha_file(p) if p.exists() else None) for p in ledgers}
    return dict(case=case, arm=arm, checkpoint_copy_sha256=copy_sha, url=captured["url"],
                request_meta={k: body.get(k) for k in ("model", "reasoning_effort", "max_completion_tokens", "response_format", "store")},
                system_message_sha256=sha(body["messages"][0]["content"].encode()), user_message_sha256=sha(user.encode()),
                payload=data, payload_text=user, payload_sha256=sha(json.dumps(data, sort_keys=True).encode()),
                observation_sha256=sha(json.dumps(data["observation"], sort_keys=True).encode()),
                observation_step=data["observation"]["solver"]["step"], failed_steps=data["observation"]["trajectory"].get("failed_steps"),
                network_calls=net["n"], blocked_requests=captured.get("blocked", 0), ledger_unchanged=before == after)
