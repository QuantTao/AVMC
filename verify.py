"""Run the physical checks for the portable CPU development replay."""
from pathlib import Path
import hashlib
import json

import numpy as np
from jsonschema import validate

from replay.kernel import FrozenReplay, balance_residual
from replay.physics import problem, exact_state, public_report
from replay.roles import ROOT, proposal_schema, CRITIQUE
from demo import MENU


def main():
    for file in json.loads((ROOT/"solver/snapshot.json").read_text()):
        assert hashlib.sha256((ROOT/file["relative_path"]).read_bytes()).hexdigest() == file["sha256"]
    # Two separately implemented Hamiltonian actions, tested across a full spectrum.
    for U in (0., 5.):
        pos = problem("position", 4, 4, 1, U, None)
        mom = problem("momentum", 4, 4, 1, U, None)
        ep = np.linalg.eigvalsh(pos.H.toarray()); ek = np.linalg.eigvalsh(mom.H.toarray())
        np.testing.assert_allclose(ep, ek, atol=1e-10, rtol=0)
        if U == 0:
            np.testing.assert_allclose(ep[0], -8., atol=1e-10)
    p = problem()
    assert len(p.states) == 80 and np.all(p.states.sum(axis=1) == 6)
    replay = FrozenReplay(p)
    w = abs(replay.psi)**2
    assert balance_residual(replay.P,replay.psi) > 1e-6
    replay.restore_balance()
    assert balance_residual(replay.P,replay.psi) < 1e-12
    np.testing.assert_allclose(w @ replay.P, w, atol=1e-13)
    assert np.all(np.linalg.matrix_power((replay.P > 0).astype(float), 8) > 0)
    _, mean, var = exact_state(p,replay.logpsi)
    np.testing.assert_allclose(np.dot(w,replay.local), mean, atol=1e-11)
    np.testing.assert_allclose(np.dot(w,abs(replay.local-mean)**2), var, atol=1e-10)
    stub_draws = np.array([[1,2,3],[1,4,5]])
    hidden = public_report(p,replay.logpsi,stub_draws,"scalable")
    assert {"E0","E_full","mc_minus_full","full_variance","squared_fidelity"}.isdisjoint(hidden)
    for name in ("faulty","healthy"):
        log = (ROOT/"verified"/name/"events.jsonl").read_text().splitlines()
        for line in log:
            event = json.loads(line)
            if event["event"] == "proposal":
                validate(event["message"], proposal_schema(MENU))
            if event["event"] == "review":
                validate(event["message"], CRITIQUE)
            if "report" in event:
                assert "E0" not in event["report"] and "energy_goal_met" not in event["report"]
    print("PASS: snapshot hashes, basis spectra, U=0 limit, kernel connectivity/balance, local-energy identity, report visibility, role schemas.")

if __name__=="__main__":
    main()
