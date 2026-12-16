"""Offline regression checks for the JAX instrumentation and the two probe readouts."""
from io import BytesIO
import json
import os
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from replay import roles
from replay.baselines import rate_insensitive, shared_plateau, triage
from replay.minsr import make_step
from replay.physics import SOLVER
import vmc


def update_checks():
    x = jnp.asarray([[0.,1.],[1.,0.],[1.,1.],[2.,1.]])
    lam = jnp.ones((len(x),3))
    params = {"a":jnp.array([.1,-.2]),"b":jnp.array([.2,.3])}
    for use_phase, archive in [(False,vmc.make_minsr_step),(True,vmc.make_minsr_step_complex)]:
        def wave(p, states, cond):
            real = states @ p["a"]
            return real + 1j * (states**2 @ p["b"]) if use_phase else real
        def local(p,states,cond):
            return states[:,0] + (1j * states[:,1] if use_phase else 0)
        old = archive(wave,local,lam,diag_shift=.05)
        new = make_step(wave,lam,.05,use_phase)
        for lr in (.01,3.):
            expected,_,_ = old(params,x,lr)
            actual,m = new(params,x,lr,local(params,x,lam))
            for a,b in zip(jax.tree.leaves(actual),jax.tree.leaves(expected)):
                np.testing.assert_allclose(a,b,rtol=2e-5,atol=2e-6)
            np.testing.assert_allclose(m["applied_update_norm"], min(float(m["raw_update_norm"]),1)
                                       if use_phase else m["raw_update_norm"],rtol=1e-5)
        e = local(params,x,lam)
        _,m = new(params,x,.01,e.at[0].set(jnp.nan))
        assert int(m["nonfinite_local"]) == 1 and int(m["nonfinite_direction"]) > 0
        _,m = new(params,x,.01,e.at[0].set(-99633.))
        assert int(m["nonfinite_local"]) == 0


def position_repair_checks():
    x = jnp.asarray([[1.,1.],[1.,1.],[1.,1.],[1.,1.]])
    lam = jnp.zeros((len(x),1))
    p = jnp.array([.1,-.2])
    def wave(params, states, cond):
        return states @ params
    energy=jnp.ones(len(x))
    _, old = make_step(wave,lam,.01,False)(p,x,.01,energy)
    q, fresh = make_step(wave,lam,.01,False,absolute_ridge_floor=1e-4)(p,x,.01,energy)
    assert int(old["nonfinite_solve"])>0 and int(fresh["nonfinite_solve"])==0
    assert float(fresh["rhs_norm"])==0 and float(fresh["applied_update_norm"])==0
    np.testing.assert_array_equal(p,q)
    x=x.at[0,0].set(2.)
    energy=jnp.array([5.,1.,1.,1.])
    _, base=make_step(wave,lam,.01,False)(p,x,.01,energy)
    _, scaled=make_step(wave,lam,.01,False,energy_sd_floor=.01)(p,x,.01,energy)
    np.testing.assert_allclose(scaled["applied_update_norm"],base["applied_update_norm"]/energy.std(),rtol=1e-5)


def readout_checks():
    data=json.loads((roles.ROOT/"verified/optimization/measurements.json").read_text())
    assert rate_insensitive(data["lr_sweep"]) and not shared_plateau(data)
    assert triage({"lr_sweep":data["lr_sweep"]})[0]=="update_scaling"
    assert triage({})[0]=="undetermined"
    assert len(data["training_comparison"])==36
    for seed in (47,59):
        initials=[r for r in data["training_comparison"] if r["seed"]==seed and r["step"]==0]
        assert initials[0]["E_full"]==initials[1]["E_full"]
    # An actual exclusion requires repeated, high-occupation, stationary trajectories.
    comparison = [{**r,"E_full":5., "condensate_fraction":.95} for r in data["training_comparison"]]
    assert shared_plateau({**data,"training_comparison":comparison})
    assert not shared_plateau({**data,"training_comparison":[r for r in comparison if r["method"]=="fullsum"]})


def response_check():
    payload={"choices":[{"finish_reason":"length","message":{"content":"{"}}],
             "usage":{"completion_tokens":128,"completion_tokens_details":{"reasoning_tokens":110}}}
    with patch.dict(os.environ,{"OPENAI_API_KEY":"dummy","VMC_MODEL":"mock","VMC_MAX_COMPLETION_TOKENS":"128"}):
        with patch("urllib.request.urlopen",return_value=BytesIO(json.dumps(payload).encode())):
            logs=[]
            try:
                roles.api_json("mock",{}, {}, logs.append)
            except roles.CompletionTruncated:
                pass
            else:
                raise AssertionError("A truncated completion was accepted")
            assert logs[0]["max_completion_tokens"]==128 and logs[0]["finish_reason"]=="length"
            assert logs[0]["usage"]["completion_tokens_details"]["reasoning_tokens"]==110


if __name__=="__main__":
    update_checks()
    position_repair_checks()
    readout_checks()
    response_check()
    print("PASS: finite-step parity in both bases, binding cap, raw nonfinite and extreme finite inputs, numerical probes, mocked truncation.")
