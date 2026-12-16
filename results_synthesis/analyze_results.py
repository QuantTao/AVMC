#!/usr/bin/env python3
"""Offline AVMC synthesis. Never imports the solver or provider adapters."""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import platform
import re
import os
import tempfile
import shutil
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
FLAGS = ('nonfinite_local', 'nonfinite_solve', 'nonfinite_direction', 'nonfinite_weights')

def read(p):
    return json.loads(p.read_text())

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def lines(p):
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()]

def public_gate(r):
    """Literal position_episode.py deterministic reviewer condition."""
    return r.get('nonfinite_solve') == 0 and r.get('distinct_states', 0) > 1 and (r.get('applied_update_norm') or 0) > 0

def recovery(r):
    if 'nonfinite_solve' not in r:
        return None
    n = r.get('applied_update_norm')
    return (all(r.get(k) == 0 for k in FLAGS) and r.get('distinct_states', 0) > 1
            and n is not None and math.isfinite(n) and n > 0)

def dump_csv(p, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w', newline='') as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: json.dumps(v, sort_keys=True, ensure_ascii=False) if isinstance(v, (dict, list)) else v for k, v in r.items()})

def load_module(name):
    spec = importlib.util.spec_from_file_location(name, HERE / (name + '.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

def usage(events):
    calls = [e for e in events if e.get('event') == 'model_call']
    us = [e.get('usage') for e in calls]
    known = [u for u in us if isinstance(u, dict)]
    d = dict(model_calls=len(calls), calls_with_usage=len(known), usage_complete=len(known) == len(calls),
             model_latency_s=sum(e.get('latency_s', 0) for e in calls),
             model_names=sorted({e.get('served_model', e.get('requested_model', 'unknown')) for e in calls}))
    for k in ['prompt_tokens', 'completion_tokens', 'total_tokens']:
        d[k + '_observed_sum'] = sum(u.get(k, 0) for u in known)
        d[k] = d[k + '_observed_sum'] if len(known) == len(calls) else None
    d['cached_prompt_tokens'] = sum(u.get('prompt_tokens_details', {}).get('cached_tokens', 0) for u in known) if len(known) == len(calls) else None
    d['reasoning_tokens'] = sum(u.get('completion_tokens_details', {}).get('reasoning_tokens', 0) for u in known) if len(known) == len(calls) else None
    costs = [e.get('cost_usd') for e in calls]
    d['model_cost_usd'] = sum(costs) if all(c is not None for c in costs) else None
    d['solver_cost_usd'] = None
    return d

PREDICTION_RUBRIC = None

def prediction_assessment(run_id,slot,action,p,before,after):
    global PREDICTION_RUBRIC
    if PREDICTION_RUBRIC is None:
        PREDICTION_RUBRIC=load_module('prediction_rubric')
    return PREDICTION_RUBRIC.assess(run_id,slot,action,p,before,after)


def catalog(repo):
    paths = sorted(repo.glob('verified/position/frozen-batch-*.json')) + sorted(repo.glob('runs/position-seed81/frozen-batch-*.json')) + sorted(repo.glob('runs/heldout-r9-inputs-*/frozen-batch-*.json')) + sorted(repo.glob('runs/heldout-controls-v1/*/control.json'))
    return [(p, read(p)) for p in paths]

def identify(p, ev, score, controls, records, repo):
    name = p.parent.name
    control = controls is not None
    seed = controls.get('seed') if control else None
    method = controls.get('method') if control else None
    seed_source='control_score.json' if seed is not None else None
    match = re.match(r'heldout-(r9|control)-(\d+)-(rule|single|pair-no-lit|pair)-', name)
    if match:
        seed, method = int(match[2]), match[3]
        seed_source='held-out filename, corroborated by numeric input match'
    if method is None:
        if 'single' in name: method = 'single'
        elif 'pair' in name: method = 'pair'
        elif name in ['first-position', 'position-rule', 'healthy', 'faulty']: method = 'rule'
        else: method = 'unknown'
    first = next((e.get('before') for e in ev if e.get('event') == 'proposal' and e.get('before')), None)
    candidates = []
    if first:
        for rp, record in records:
            for r in record.get('measurements', []):
                obs = {k:v for k,v in r.items() if k not in ['batch', 'absolute_ridge_floor']}
                if r.get('batch') == 'repeated' and r.get('absolute_ridge_floor') == 0 and obs == first:
                    candidates.append(str(rp.relative_to(repo)))
                    seed = record['config']['seed'] if seed is None else seed
                    if seed_source is None: seed_source='exact archived initial numeric observation match'
    if seed is None and '91' in name: seed,seed_source = 91,'development filename'
    if seed is None and name == 'position-pair-81': seed,seed_source = 81,'intended seed in empty-run filename'
    if seed is None:
        seed = next((e['seed'] for e in ev if 'seed' in e), None)
        if seed is not None: seed_source='baseline event'
    position = 'finite_nonzero_update' in score or 'position' in name or control or match is not None
    if not position:
        case, split = 'momentum_kernel_fixture', 'development_fixture'
    elif control:
        case, split = 'healthy_U8', 'heldout'
    else:
        case = 'R9_U32'
        split = 'heldout' if match else 'development'
        if not first and not match: case='unidentified_position_attempt'
    return dict(seed=seed, seed_provenance=seed_source,method=method, case=case, split=split, record_candidates=candidates,
                input_match_unique=len(candidates) == 1, initial=first)

def extract_episode(p, repo, records, duplicate):
    ev = lines(p)
    sp, cp = p.parent / 'private_score.json', p.parent / 'control_score.json'
    score, cs = read(sp) if sp.exists() else {}, read(cp) if cp.exists() else None
    ident = identify(p, ev, score, cs, records, repo)
    initial = ident.pop('initial') or {}
    run_id = str(p.parent.relative_to(repo))
    r = dict(episode_id=run_id, source_events=str(p.relative_to(repo)), events_sha256=sha(p),
             private_score_source=str(sp.relative_to(repo)) if sp.exists() else None,
             control_score_source=str(cp.relative_to(repo)) if cp.exists() else None,
             **ident, duplicate_of=duplicate, included_primary=ident['split'] == 'heldout' and duplicate is None,
             record_status='empty_missing_score' if not ev else 'missing_score' if not score else 'recorded',
             event_count=len(ev), initial_frozen_update_recovered=recovery(initial),
             initially_informative=public_gate(initial) if initial else None)
    slot, pending, slots = 1, {}, []
    for e in ev:
        kind = e.get('event')
        if kind == 'proposal': pending.update(proposal=e.get('message', {}), before=e.get('before', {}))
        elif kind == 'measurement': pending.update(action=e['action'], after=e['report'])
        elif kind == 'review':
            pending['review'] = e.get('message', e)
            slots.append(dict(slot=slot, **pending)); pending = {}; slot += 1
        elif kind == 'rejected':
            pending['rejected_reason'] = e.get('reason')
            slots.append(dict(slot=slot, **pending)); pending = {}; slot += 1
    if pending: slots.append(dict(slot=slot, **pending, incomplete=True))
    actions = [s['action'] for s in slots if 'action' in s]
    proposals = [s['proposal'] for s in slots if 'proposal' in s]
    reviews = [s['review'] for s in slots if 'review' in s]
    measurements = [s['after'] for s in slots if 'after' in s]
    final = measurements[-1] if measurements else initial
    used = score.get('used_slots', score.get('actions_charged', len(slots)))
    top_label=lambda p: (p.get('hypotheses') or [{}])[0].get('label')
    r.update(used_slots=used, completed_slots=len(reviews), rejected_slots=sum('rejected_reason' in s for s in slots),
             rejected_reasons=[s['rejected_reason'] for s in slots if 'rejected_reason' in s],
             first_proposer_diagnosis=top_label(proposals[0]) if proposals else None,
             final_proposer_diagnosis=top_label(proposals[-1]) if proposals else None,
             first_reviewer_diagnosis=reviews[0].get('original_diagnosis') if reviews else None,
             final_reviewer_diagnosis=reviews[-1].get('original_diagnosis') if reviews else None,
             reviewer_diagnoses=[x.get('original_diagnosis') for x in reviews],
             reviewer_decisions=[x.get('decision') for x in reviews],
             proposer_actions=actions, first_action=actions[0] if actions else None,
             proposer_stop_slots=[s['slot'] for s in slots if s.get('action') == 'stop'],
             reviewer_stop_slots=[s['slot'] for s in slots if s.get('review', {}).get('decision') not in [None, 'continue']],
             final_reviewer_decision=reviews[-1].get('decision') if reviews else None,
             private_decision=score.get('decision', score.get('episode_outcome')),
             termination_slot=used if used else None,
             termination_trigger='proposer_stop_and_reviewer_stop' if actions and actions[-1] == 'stop' and reviews and reviews[-1].get('decision') != 'continue' else 'proposer_stop' if actions and actions[-1] == 'stop' else 'reviewer_stop' if reviews and reviews[-1].get('decision') != 'continue' else 'budget_exhausted' if used == 3 else 'incomplete',
             finite_solve=final.get('nonfinite_solve') == 0 if final else score.get('finite_solve'),
             final_applied_update_norm=final.get('applied_update_norm'), final_distinct_states=final.get('distinct_states', score.get('distinct_states')),
             frozen_update_recovered=recovery(final) if final else (False if score.get('finite_nonzero_update') is False else None),
             public_gate_passed=public_gate(final) if 'nonfinite_solve' in final else None,
             private_finite_nonzero_update=score.get('finite_nonzero_update'),
             first_recovery_slot=0 if recovery(initial) else next((s['slot'] for s in slots if recovery(s.get('after', {}))), None),
             ridge_interventions=actions.count('ridge'), resampling_checks=actions.count('resample'),
             intervention_count=sum(a in ['ridge','resample'] for a in actions),
             energy_goal_met=score.get('energy_goal_met'), energy_outcome_measured=score.get('energy_goal_met') is not None,
             claimed_energy_goal_any=any(x.get('claimed_energy_goal', False) for x in reviews),
             unsupported_energy_claims=sum(x.get('claimed_energy_goal', False) and score.get('energy_goal_met') is not True for x in reviews),
             archived_score=score, archived_control_score=cs,
             **usage(ev))
    r['premature_proposer_stop'] = any(s.get('action') == 'stop' and recovery(s.get('after', {})) is False for s in slots)
    r['premature_reviewer_stop'] = any(s.get('review', {}).get('decision') in ['fixed','healthy'] and recovery(s.get('after', {})) is False for s in slots)
    r['premature_stopping'] = r['premature_proposer_stop'] or r['premature_reviewer_stop']
    r['healthy_control_preserved'] = r['frozen_update_recovered'] if r['case'] == 'healthy_U8' else None
    r['healthy_immediate_stop'] = actions[:1] == ['stop'] if r['case'] == 'healthy_U8' and actions else None
    r['unnecessary_healthy_ridge_interventions'] = actions.count('ridge') if r['case'] == 'healthy_U8' else None
    r['healthy_resampling_checks'] = actions.count('resample') if r['case'] == 'healthy_U8' else None
    r['unnecessary_post_recovery_interventions'] = sum(s.get('action') in ['ridge','resample'] and public_gate(s.get('before', {})) for s in slots)
    r['no_op_interventions'] = sum(s.get('action') in ['ridge','resample'] and s.get('before') == s.get('after') for s in slots)
    r['ridge_below_existing_effective_ridge'] = sum(s.get('action') == 'ridge' and s.get('before', {}).get('ridge', 0) > 1e-4 for s in slots)
    r['repeated_archived_resampling'] = max(0, actions.count('resample') - 1)
    sr = []
    for s in slots:
        p0, rv = s.get('proposal', {}), s.get('review', {})
        pred = prediction_assessment(run_id, s['slot'], s.get('action'), p0, s.get('before', {}), s.get('after', {}))
        independent = pred['prediction_independent_verdict']
        sr.append(dict(episode_id=run_id, split=r['split'], seed=r['seed'], method=r['method'], case=r['case'],
                       **s, **pred, reviewer_prediction_verdict=rv.get('verdict'),
                       reviewer_verdict_correct=(rv.get('verdict') == independent) if independent in ['supported','refuted'] else None,
                       frozen_update_recovered=recovery(s.get('after', {})),
                       no_op_intervention=s.get('action') in ['ridge','resample'] and s.get('before') == s.get('after')))
    r['prediction_verdicts'] = [s.get('reviewer_prediction_verdict') for s in sr]
    r['prediction_independent_verdicts'] = [s.get('prediction_independent_verdict') for s in sr]
    r['prediction_assessable_slots'] = sum(s['reviewer_verdict_correct'] is not None for s in sr)
    r['prediction_correct_verdicts'] = sum(s['reviewer_verdict_correct'] is True for s in sr)
    r['prediction_incorrect_verdicts'] = sum(s['reviewer_verdict_correct'] is False for s in sr)
    r['prediction_fully_measured_slots'] = sum(s.get('prediction_full_claim_measured') is True for s in sr)
    r['reviewer_diagnosis_changed'] = len(set(r['reviewer_diagnoses']))>1
    r['numerical_elapsed_s_observed'] = sum(e['elapsed_s'] for e in ev if e.get('event') in ['baseline','measurement'] and isinstance(e.get('elapsed_s'),(int,float))) if any(isinstance(e.get('elapsed_s'),(int,float)) for e in ev) else None
    return r, sr

def aggregate(episodes, random_expected):
    groups = defaultdict(list)
    for r in episodes:
        if r['included_primary']: groups[(r['split'],r['case'],r['method'])].append(r)
    result = []
    counts = ['premature_stopping','ridge_interventions','resampling_checks','intervention_count','unnecessary_post_recovery_interventions','no_op_interventions','repeated_archived_resampling','unsupported_energy_claims','model_calls','prediction_assessable_slots','prediction_correct_verdicts','prediction_incorrect_verdicts','prediction_fully_measured_slots','rejected_slots']
    for (split,case,method), rs in sorted(groups.items()):
        d = dict(split=split,case=case,method=method,n_seeds=len(rs),seed_ids=[r['seed'] for r in rs],
                 estimand='observed archived episodes; descriptive',frozen_update_recovered=sum(r['frozen_update_recovered'] is True for r in rs),
                 recovery_rate=sum(r['frozen_update_recovered'] is True for r in rs)/len(rs),
                 mean_termination_slot=sum(r['termination_slot'] for r in rs)/len(rs),
                 mean_first_recovery_slot_among_recovered=sum(r['first_recovery_slot'] for r in rs if r['first_recovery_slot'] is not None)/sum(r['first_recovery_slot'] is not None for r in rs) if any(r['first_recovery_slot'] is not None for r in rs) else None,
                 energy_outcomes_measured=sum(r['energy_outcome_measured'] for r in rs),
                 healthy_controls_preserved=sum(r['healthy_control_preserved'] is True for r in rs) if case == 'healthy_U8' else None,
                 healthy_immediate_stops=sum(r['healthy_immediate_stop'] is True for r in rs) if case == 'healthy_U8' else None)
        for k in counts: d[k + '_total'] = sum(r[k] for r in rs)
        for k in ['first_proposer_diagnosis','final_proposer_diagnosis','first_reviewer_diagnosis','final_reviewer_diagnosis']:
            d[k+'_counts']=dict(Counter(r[k] for r in rs if r[k] is not None))
        d['reviewer_diagnosis_changed_total']=sum(r['reviewer_diagnosis_changed'] for r in rs)
        d['proposer_stop_total']=sum(bool(r['proposer_stop_slots']) for r in rs)
        d['reviewer_stop_total']=sum(bool(r['reviewer_stop_slots']) for r in rs)
        d['unnecessary_healthy_ridge_interventions_total']=sum(r['unnecessary_healthy_ridge_interventions'] for r in rs) if case=='healthy_U8' else None
        for k in ['total_tokens','prompt_tokens','completion_tokens','cached_prompt_tokens','reasoning_tokens','model_latency_s','model_cost_usd']:
            d[k + '_total'] = sum(r[k] for r in rs) if all(r[k] is not None for r in rs) else None
        d['mean_model_latency_s'] = d['model_latency_s_total']/len(rs)
        d['mean_interventions'] = d['intervention_count_total']/len(rs)
        result.append(d)
    # Exact random expectations are per seed, each order weighted 1/2.
    for case in ['R9_U32','healthy_U8']:
        rs = [r for r in random_expected if r['seed'] in [401,529] and r['case'] == case]
        if not rs: continue
        d = dict(split='heldout',case=case,method='random',n_seeds=len(rs),seed_ids=[r['seed'] for r in rs],
                 estimand='exact expectation over two equiprobable permutations, not sampled runs',
                 frozen_update_recovered=sum(r['recovery_probability'] for r in rs),
                 recovery_rate=sum(r['recovery_probability'] for r in rs)/len(rs),
                 mean_termination_slot=sum(r['expected_termination_slot'] for r in rs)/len(rs),
                 mean_first_recovery_slot_among_recovered=sum(r['expected_first_recovery_slot'] for r in rs)/len(rs),
                 mean_interventions=sum(r['expected_interventions'] for r in rs)/len(rs),
                 intervention_count_total=sum(r['expected_interventions'] for r in rs),
                 ridge_interventions_total=sum(r['expected_ridge_interventions'] for r in rs),
                 resampling_checks_total=sum(r['expected_resampling_checks'] for r in rs),
                 premature_stopping_total=0,no_op_interventions_total=0,repeated_archived_resampling_total=0,
                 unsupported_energy_claims_total=0,model_calls_total=0,total_tokens_total=0,prompt_tokens_total=0,
                 completion_tokens_total=0,cached_prompt_tokens_total=0,reasoning_tokens_total=0,
                 model_latency_s_total=0,mean_model_latency_s=0,model_cost_usd_total=0,
                 energy_outcomes_measured=0,healthy_controls_preserved=len(rs) if case=='healthy_U8' else None,
                 healthy_immediate_stops=len(rs) if case=='healthy_U8' else None,
                 prediction_assessable_slots_total=None,prediction_correct_verdicts_total=None,prediction_incorrect_verdicts_total=None)
        result.append(d)
    order={m:i for i,m in enumerate(['rule','single','pair','pair-no-lit','random'])}
    return sorted(result,key=lambda r:(r['case'],order[r['method']]))

def md_table(rows, cols):
    def val(x):
        if x is None: return 'unmeasured'
        if isinstance(x,float): return f'{x:.3f}'.rstrip('0').rstrip('.')
        if isinstance(x,list): return ', '.join(map(str,x))
        return str(x).replace('|','/').replace('\n',' ')
    return '| ' + ' | '.join(label for _,label in cols) + ' |\n|' + '|'.join('---' for _ in cols) + '|\n' + '\n'.join('| ' + ' | '.join(val(r.get(key)) for key,_ in cols) + ' |' for r in rows)

def figures(out, agg, eps, slots, dev):
    os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'avmc-matplotlib-cache'))
    os.environ.setdefault('XDG_CACHE_HOME',str(Path(tempfile.gettempdir())/'avmc-font-cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    import numpy as np
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.titlesize':11,'axes.labelsize':9,
                         'pdf.fonttype':42,'ps.fonttype':42,'savefig.dpi':300,'axes.spines.top':False,'axes.spines.right':False})
    dest = out/'figures'; dest.mkdir(exist_ok=True)
    def save(fig,name):
        fig.savefig(dest/(name+'.pdf'),bbox_inches='tight',metadata={'Creator':'AVMC offline synthesis','CreationDate':None,'ModDate':None})
        fig.savefig(dest/(name+'.png'),bbox_inches='tight',dpi=300)
        plt.close(fig)
    methods = ['rule','single','pair','pair-no-lit','random']
    a = {r['method']:r for r in agg if r['case']=='R9_U32'}
    fig,axs=plt.subplots(1,3,figsize=(10.2,3.0),layout='constrained')
    colors=['#394B59','#237F8C','#CE7058','#9B6A9C','#7E8C45']
    for ax,key,title,ylim in zip(axs,['recovery_rate','mean_termination_slot','mean_interventions'],['Frozen-update recovery','Termination slot','Interventions'],[(0,1.18),(0,3.35),(0,2.35)]):
        vals=[a[m][key] for m in methods]
        bars=ax.bar(range(5),vals,color=colors,width=.66)
        bars[-1].set_hatch('///')
        bars[-1].set_edgecolor('#49522e')
        ax.set(xticks=range(5),xticklabels=methods,title=title,ylim=ylim)
        ax.tick_params(axis='x',rotation=30)
        for b,v,m in zip(bars,vals,methods):
            ax.text(b.get_x()+b.get_width()/2,v+.035,f'{int(v*2)}/2' if key=='recovery_rate' else f'{v:g}',ha='center',fontsize=8)
        ax.grid(axis='y',alpha=.17); ax.set_axisbelow(True)
    fig.suptitle('Held-out R9 frozen reconstruction: two paired seeds',fontsize=12)
    save(fig,'heldout_method_comparison')
    # Exact per-slot seed401 measurements, preserving stopping boundary.
    fig,axs=plt.subplots(1,2,figsize=(10.0,3.6),layout='constrained',gridspec_kw={'width_ratios':[1.5,1]})
    labels=[]
    rs=[r for r in eps if r['included_primary'] and r['case']=='R9_U32' and r['seed']==401]
    for y,m in enumerate(methods[:-1]):
        r=next(z for z in rs if z['method']==m); labels.append(m)
        ss=[s for s in slots if s['episode_id']==r['episode_id']]
        for s in ss:
            ok=s['frozen_update_recovered']; x=s['slot']
            axs[0].scatter(x,y,s=160,marker='s',c='#237F8C' if ok else '#CE7058',zorder=3)
            axs[0].text(x,y+.25,s['action'],ha='center',va='top',fontsize=8)
        axs[0].plot([0,r['termination_slot']],[y,y],color=colors[y],alpha=.5,zorder=1)
        axs[0].vlines(r['termination_slot']+.18,y-.12,y+.12,color='black',linewidth=1)
    labels+=['random: ridge first','random: resample first']
    for y,xs in [(4,[1,2]),(5,[1])]:
        for x in xs:
            ok= x==2 if y==4 else True
            axs[0].scatter(x,y,s=160,marker='s',c='#237F8C' if ok else '#CE7058')
            axs[0].text(x,y+.25,'ridge' if y==4 and x==1 else 'resample',ha='center',va='top',fontsize=8)
        axs[0].vlines(max(xs)+.18,y-.12,y+.12,color='black',linewidth=1)
    axs[0].set(yticks=range(6),yticklabels=labels,xticks=[1,2,3],xlim=(.5,3.6),ylim=(-.7,5.7),xlabel='Decision slot',title='Seed 401: actions and stopping')
    axs[0].invert_yaxis()
    axs[0].legend(handles=[Line2D([],[],color='#CE7058',marker='s',linestyle='',label='not recovered'),Line2D([],[],color='#237F8C',marker='s',linestyle='',label='finite nonzero update')],loc='lower right',fontsize=7)
    record=next(r for r in rs if r['method']=='rule')
    ss=[s for s in slots if s['episode_id']==record['episode_id']]
    states=[ss[0]['before'],ss[0]['after'],ss[1]['after']]
    axs[1].bar(range(3),[0,0,states[2]['applied_update_norm']],color=['#8A8F94','#CE7058','#237F8C'])
    for x,s in enumerate(states):
        text='undefined' if s['applied_update_norm'] is None else f"{s['applied_update_norm']:.4g}"
        axs[1].text(x,(s['applied_update_norm'] or 0)+.07,text,ha='center')
        axs[1].text(x,-.27,f"{s['distinct_states']} {'state' if s['distinct_states']==1 else 'states'}",ha='center',fontsize=8)
    axs[1].set(xticks=range(3),xticklabels=['Initial','Ridge','Resampled'],ylim=(-.4,2.15),ylabel='Applied update norm',title='Finite solve does not imply nonzero update')
    save(fig,'seed401_reviewer_comparison')
    # Control numerical preservation and distinct resource/label behavior.
    a={r['method']:r for r in agg if r['case']=='healthy_U8'}
    fig,axs=plt.subplots(1,2,figsize=(8.8,3.0),layout='constrained')
    for ax,key,title in zip(axs,['healthy_controls_preserved','healthy_immediate_stops'],['Finite nonzero control update preserved','Immediate proposer stop']):
        vals=[a[m][key] for m in methods]
        ax.bar(range(5),vals,color=colors,width=.66)
        for x,v in enumerate(vals): ax.text(x,v+.06,f'{v:g}/2',ha='center',fontsize=8)
        ax.set(xticks=range(5),xticklabels=methods,ylim=(0,2.5),yticks=[0,1,2],title=title)
        ax.tick_params(axis='x',rotation=25)
    save(fig,'healthy_control_preservation')
    word=[r for r in dev if r.get('experiment_family')=='prediction-wording']
    assert len(word)==8
    # Accept family spelling used by companion module; prefer explicit wording presence.
    if not word: word=[r for r in dev if r.get('prediction_wording') in ['finite','nonzero','finite_only','finite_nonzero']]
    fig,ax=plt.subplots(figsize=(9.0,3.3),layout='constrained')
    if word:
        from matplotlib.patches import Rectangle
        labs=[f"{r['seed']} {r['method']}\n{r.get('prediction_wording')}" for r in word]
        for x,r in enumerate(word):
            cells=[(r['verdict_correct'],'correct' if r['verdict_correct'] else 'incorrect'),
                   (not r['premature_stopping'],'premature' if r['premature_stopping'] else 'valid'),
                   (not r['unsupported_energy_claim'],'claim' if r['unsupported_energy_claim'] else 'no claim')]
            for y,(passed,label) in enumerate(cells):
                ax.add_patch(Rectangle((x-.47,y-.43),.94,.86,facecolor='#237F8C' if passed else '#CE7058'))
                ax.text(x,y,label,ha='center',va='center',color='white',fontsize=7)
        ax.set(xticks=range(len(word)),xticklabels=labs,yticks=[0,1,2],
               yticklabels=['Prediction verdict','Recovery stop','Energy-goal boolean'],
               xlim=(-.6,len(word)-.4),ylim=(2.6,-.7),title='Development wording test: prediction verdicts and stopping decisions')
        ax.tick_params(axis='both',length=0,labelsize=7)
        for spine in ax.spines.values():spine.set_visible(False)
    save(fig,'development_prediction_wording')

def report(out, eps, agg, slots, dev, validations, manifest):
    fault=[r for r in agg if r['case']=='R9_U32']
    ctrl=[r for r in agg if r['case']=='healthy_U8']
    seed401=[dict(r,first_recovery_display=r['first_recovery_slot'] if r['first_recovery_slot'] is not None else 'not reached') for r in eps if r['included_primary'] and r['case']=='R9_U32' and r['seed']==401]
    faulty_episodes=sorted([dict(r,first_recovery_display=r['first_recovery_slot'] if r['first_recovery_slot'] is not None else 'not reached') for r in eps if r['included_primary'] and r['case']=='R9_U32'],key=lambda r:(r['seed'],r['method']))
    report_text='''# AVMC core results synthesis

## Scope and evidential status

This synthesis evaluates archived **position-space frozen-update reconstructions** for the Bose-Hubbard model, L=N=6, J=1, U/J=32 (R9), with qualified U/J=8 controls. Development seeds are 81 and 91; the primary comparison uses seeds 401 and 529. The core held-out dataset contains eight faulty and eight healthy episodes across rule, single, pair and pair-no-lit. The random comparator is an offline exact enumeration, not a new neural or model experiment. The separate AVMC extension sweep is excluded. The five-page November 18 plan additionally requires stable training after resampling for physical recovery; that broader endpoint remains unmeasured here.

**Observed:** the selected archived batch becomes informative after resampling, whereas a positive ridge on the repeated one-state batch produces a finite zero update. **Interpretation:** frozen-update repair requires attention to sampling information as well as solve finiteness. **Hypothesis for future testing:** an enforced observation gate could reduce false stops in model reviewers. This dataset does not test subsequent training stability or energy convergence.

## Held-out faulty episodes

'''+md_table(fault,[('method','Method'),('n_seeds','Seeds'),('frozen_update_recovered','Recovered / 2'),('premature_stopping_total','Premature stops'),('mean_termination_slot','Mean termination slot'),('mean_interventions','Mean interventions'),('model_calls_total','Model calls'),('total_tokens_total','Tokens'),('mean_model_latency_s','Mean model wait (s)')])+'''

Rule and single recover a finite nonzero update on both held-out seeds. Pair and pair-no-lit each recover on seed 529 and terminate after ridge-only finite-zero results on seed 401. The two paired seed-401 reviewers acknowledge the zero update in their explanations but issue `fixed`. Their outcome predictions include a nonzero update under a singular-conditioning hypothesis; that outcome is not realized even though both label the prediction `supported`. The single reviewer also initially labels the finite-nonzero prediction `supported`, but continues and requests resampling. These are descriptive paired observations, not evidence of causal superiority of a policy architecture or of literature access.

Mean termination includes every decision slot, including `stop`; it differs from first recovery. Random's exact mean first recovery and termination are both 3/2 slots on each R9 seed. A resample-first order recovers at slot 1; ridge-first recovers at slot 2. Each order has probability 1/2 without replacement, and the deterministic public reviewer gate is applied after each action. The unused second action is not charged after a gate pass. Random does not receive a diagnosis or a prediction-verdict accuracy score.

### Paired episode matrix

'''+md_table(faulty_episodes,[('seed','Seed'),('method','Method'),('first_proposer_diagnosis','First proposer label'),('final_reviewer_diagnosis','Final reviewer label'),('frozen_update_recovered','Frozen recovery'),('first_recovery_display','First recovery'),('termination_slot','Termination'),('proposer_actions','Actions')])+'''

## Seed 401 and reviewer configurations

'''+md_table(seed401,[('method','Configuration'),('first_proposer_diagnosis','Initial proposer top label'),('first_reviewer_diagnosis','First reviewer label'),('final_reviewer_diagnosis','Final reviewer label'),('proposer_actions','Realized actions'),('first_recovery_display','First recovery slot'),('termination_slot','Termination slot'),('final_reviewer_decision','Final review'),('premature_stopping','Premature stop')])+'''

All four seed-401 policies begin with the same ridge action and receive an applied norm of exactly 0, one distinct state, zero metric trace, and zero nonfinite-solve count. Rule and single continue to the same archived diversified batch: 30 distinct states and applied norm 1.7968956232. Rule stops through its reviewer at slot 2. Single recovers at slot 2, then explicitly selects `stop` at slot 3; its final `poor_mixing` label differs from its first `linear_solve` review. Pair and pair-no-lit terminate at slot 1 without nonzero-update recovery. The deterministic and self-review contexts are not interchangeable: single receives its own proposal; pair receives the prediction and measurement without the proposer's ranking/confidence. Literature is removed only in pair-no-lit. The historical base reviewer instruction defines `fixed` as the mechanism under test without an explicit nonzero threshold; the deterministic reviewer implements a numeric gate. Matched stricter-wording tests below used development seeds only; no new seed-401 reviewer calls were made.

![Seed 401 reviewer comparison](figures/seed401_reviewer_comparison.png)

## Healthy controls

'''+md_table(ctrl,[('method','Method'),('healthy_controls_preserved','Numerical preservation / 2'),('healthy_immediate_stops','Immediate proposer stops / 2'),('ridge_interventions_total','Ridge actions'),('resampling_checks_total','Resampling checks'),('repeated_archived_resampling_total','Repeated archived retrievals'),('mean_termination_slot','Mean termination slot')])+'''

Both U/J=8 controls remain numerically informative under every method. This preservation endpoint does not imply correct diagnosis or efficient stopping. Rule takes no intervention, but the hard-coded reviewer calls the initially healthy mechanism `linear_solve` and returns `fixed`. Single seed 529 selects `stop` while its reviewer says `continue`; both decisions are retained. Pair-no-lit seed 529 requests the same archived resampled batch twice. The second retrieval is identical evidence, not an independent replicate; its scalar report is unchanged and a vector-direction change is unmeasured. Healthy resampling is reported as an additional diagnostic check, separate from an unnecessary ridge repair; it cannot by itself establish a fault. Control qualification uses two independent fresh audits including doubled length at matching checkpoint hashes; the policy's lookup retrievals are not those independent audits.

## Resource accounting

'''+md_table(agg,[('case','Case'),('method','Method'),('model_calls_total','Calls'),('prompt_tokens_total','Prompt tokens'),('completion_tokens_total','Completion tokens'),('total_tokens_total','Total tokens'),('model_latency_s_total','Model wait, total s'),('model_cost_usd_total','API cost, USD')])+'''

Cached prompt tokens are included within prompt totals and also exported separately. Provider wait is measured; the numerical runtime and end-to-end episode wall time are unmeasured for these position traces. Random is analytically enumerated locally; the API resource entries are exact zeroes.

## Prediction assessment

`slot_results.csv` preserves each prediction, falsifier, before/after observation, reviewer verdict and independent assessment. The independent rubric uses 22 explicitly reviewed archived wording profiles and assesses central scalar outcomes (finiteness or reduced nonfinite counts, positive norm, diversity, metric/RHS positivity, or an explicitly promised decrease). Unknown wordings remain unmeasured rather than being inferred by keyword. Scalar components and full-claim measurement status are separate; vector-or-materiality disjunctions do not earn verdict accuracy merely because finiteness is preserved. It is separate from archived scoring. A prediction containing a finite and nonzero outcome is not supported by a finite zero update. Direction, sign, alignment and vaguely similar scale are unmeasured when only scalar norms or no tolerance are archived. A `stop` action only reuses the current observation: predictions about future fresh batches remain unmeasured. Conditional predictions are coded by whether their hypothesized numeric outcome occurred, not by asserting the conditional sentence is logically false. Counts therefore use an explicit assessable-slot denominator; they are not an automatic semantic gold standard. Original diagnoses are reported as labels without inventing a unique gold label for the compound frozen failure.

'''+md_table([r for r in agg if r['method']!='random'],[('case','Case'),('method','Method'),('prediction_assessable_slots_total','Assessable central outcomes'),('prediction_correct_verdicts_total','Matching reviewer verdicts'),('prediction_incorrect_verdicts_total','Mismatches'),('prediction_fully_measured_slots_total','Entire claim measured')])+'''

These denominators differ because explicit measurable claims differ across policies; this is not a common accuracy benchmark or evidence of role superiority. Correctness of a prediction verdict and correctness of a stopping decision are scored separately.

## Matched development reviewer experiments

The fourteen matched logs are reviewer-only tests on ridge-only finite-zero readouts, not fourteen new end-to-end episodes or held-out replications. Legacy and explicit-context versions remain separate from the finite-only versus finite-nonzero wording manipulation.

'''+md_table(dev,[('prompt_version','Reviewer test'),('seed','Seed'),('method','Role'),('prediction_wording','Wording'),('reviewer_verdict','Verdict'),('verdict_correct','Verdict correct'),('reviewer_decision','Decision'),('premature_stopping','Premature'),('unsupported_energy_claim','Energy claim unsupported')])+'''

All matched tests observe a finite solve and an exactly zero applied norm. Finite-only wording can be correctly supported while a `fixed` stop still fails the recovery criterion. Finite-nonzero wording must be refuted on this readout. The finite-only arm has four correct supported verdicts; the finite-nonzero arm has two correct refutations and two supported verdicts inconsistent with the requested nonzero outcome. All eight wording-test reviewers return `fixed`. Across all fourteen matched tests, thirteen premature recovery-stop recommendations and four unsupported structured energy booleans occur. The explicit-v2 context also returns `fixed` in all four tests despite its finite-and-positive instruction. The matched reviewer tests expose the full proposal to both roles, whereas ordinary paired episodes hide the proposer ranking; the wording trials run in a fixed order without replicated randomized calls. Boolean energy-goal claims in these tests are unsupported because no checkpoint energy is measured, even where the explanation disclaims an energy conclusion. See `development_findings.md` for version-specific details. Their 14 calls total 22,878 tokens and 28.980229 seconds of recorded model wait; no dollar charges are archived.

## No-ops, costs and unmeasured outcomes

On seed 529, pair-no-lit recovers on its first resample, then requests a ridge floor of 0.0001 below the existing effective ridge 0.0040454343. The report is unchanged: this is a no-op, not evidence of an additional repair. In minSR the floor is combined with the trace-scaled ridge by a maximum. Repeated `resample` requests select the same archived row. `stop` is not counted as an intervention or as an independent remeasurement.

Model calls, provider token counts (including cached prompts and reasoning where supplied) and measured provider wait are taken directly from events, including rejected calls. The main model is identified by its archived requested/served names. Recorded latency is not solver time or total experiment wall time. Pricing, actual API charges and current model prices are not archived, so live-model dollar costs are unmeasured; they are not reconstructed from current prices. A no-model policy has zero API calls/tokens/API cost, while numerical compute cost remains unmeasured. Failed development requests lacking usage retain null token totals rather than being priced as zero. All position episode energy-goal outcomes are null: they are unmeasured, neither successes nor failures. Training stability, energy convergence, new independent post-repair sampling confirmation and time-to-energy-threshold are not measured by this frozen replay.

## Limitations and paper-ready interpretation

The narrow endpoint is recovery of one informative frozen update under an archived lookup model. The R9 mechanism is a reconstruction associated with high-U compound failures, not a demonstrated sustained neural training repair. Repeated seeds of this mechanism are not independent mechanisms. Two held-out seeds provide no basis for causal claims, significance tests, precise population success rates, or architecture ranking. Model responses are single realizations without repeated API sampling. Pair-no-lit was run at a later date; time and model stochasticity are not controlled by this comparison. The inspected repository has no Git commit metadata. Source, frozen input and protocol hashes are archived, but complete main episode request payloads and execution environments are not recorded. Baseline exactness is conditional on these archived lookup rows and the explicitly chosen deterministic gate.

Suggested paper text: “On two held-out position-space frozen-update reconstructions, rule and self-review policies recovered finite nonzero updates in both cases, while paired reviewers with and without literature each stopped prematurely on one case after ridge regularization produced a finite zero update. An exact two-order random comparator, coupled to the deterministic observation gate, recovered in both cases with an expected 1.5 action slots. These observations reveal a distinction between solve finiteness and informative update recovery; they do not establish differences in subsequent training stability, energy convergence, or causal superiority of agent architectures.”

Figure files provide vector PDFs with embedded TrueType fonts and 300 dpi PNG companions. Hatched random bars show exact conditional expectations; no sampling uncertainty or causal effect is inferred.

## Reproduction and provenance

Run `python3 analyze_results.py --repo /path/to/vmc_replay --out /new/output/directory`. Only archived records, source files and checkpoint bytes are read; no solver or provider adapter is imported. The script regenerates baseline enumerations, CSVs, tables, reports, a source manifest, and figures. `validation.json` records consistency checks and input immutability. `audit.md` and `source_manifest.json` identify data gaps and source hashes. CSV nulls are empty cells; zeroes are measured zeroes or exact policy accounting.
'''
    (out/'results_report.md').write_text(report_text)
    audit_notes=(HERE/'audit_findings.md').read_text() if (HERE/'audit_findings.md').exists() else ''
    audit='''# AVMC provenance and audit

Analysis date: 2026-11-26 (user timezone America/New_York). The extension sweep is excluded. Input files are never written. SHA-256 values are in `source_manifest.json`; the same inventory was hashed before and after analysis. Script environment and assertions are in `validation.json`.

## Record inventory

'''+md_table(eps,[('episode_id','Episode'),('split','Split'),('seed','Seed'),('method','Method'),('record_status','Status'),('rejected_slots','Rejected slots'),('duplicate_of','Duplicate of')])+'''

## Rules and interpretations

The original `private_score.finite_nonzero_update` is the positive-norm boolean emitted by the runner. The synthesis additionally requires all four finite flags to equal zero, diversity >1, and a finite positive applied norm. The random stop gate exactly matches the original deterministic reviewer (`nonfinite_solve == 0`, `distinct_states > 1`, positive applied norm); the stricter assessment is also logged. These agree on every included recorded input. No scoring rule is modified.

Proposer stop and reviewer stop are separate fields. Ending because the proposer selected stop can leave the last reviewer decision at continue. Reviewer-only experiments are kept in `development_results.csv`. The byte-identical first-position and verified/position-rule traces appear as provenance rows, with one marked duplicate; neither enters held-out aggregates. All known failed and empty runs remain in the inventory. Training-score files without episode events are inventoried separately, not misidentified as new policy episodes. Exact enumeration branches are not counted as additional independent seeds.

## Supporting training archives

`training_archive_inventory.csv` inventories every archived core training/config directory, including failure records, saved evaluation counts, run summaries and checkpoint-file availability. Some supporting qualification folders retain checkpoint hashes and scores without parameter files. These omissions limit restoration of those historical fits; the archived frozen observations and the two held-out healthy-control checkpoint files used by this synthesis are available and verified. Supporting training records never enter the policy episode denominator.

## Unresolved measurement gaps

- The five-page project_plan.pdf was text-extracted and inspected using the bundled Python PDF runtime. Its R9 physical gate requires stable training after resampling; only the frozen part is observed here.
- Full serialized requests/prompts are missing for main episodes; matching source can support reconstruction but cannot prove which historical version was executed.
- Several development run names omit policy method or record identity; unknown method stays unknown and exact observed-input matches are retained, not invented.
- No per-episode numerical compute time, actual monetary bill, post-repair training trajectory or checkpoint energy is measured.
- Prediction coding of free text is a documented analyst rubric; unmeasured directional and future claims remain separate from central scalar assessments.
- No seed-401 rerun under v2 or finite-only/nonzero reviewer wording exists; that reviewer manipulation is confined to development seeds 81/91.
- The absent random script is replaced by an explicitly specified equivalent standalone baseline, with healthy initial stop and exact public gate stated in code and report.

'''+audit_notes
    (out/'audit.md').write_text(audit)
    (out/'README.md').write_text('''# AVMC reproducible core synthesis

This directory analyzes the archived core position-space frozen replay only. It makes no API calls and runs no training. Dependencies: Python >=3.10, NumPy and Matplotlib (only plotting requires them). All extraction, auditing and exact random enumeration use the Python standard library.

```bash
python3 -m pip install -r /path/to/results_synthesis/requirements-analysis.txt
python3 /path/to/results_synthesis/analyze_results.py --repo /path/to/vmc_replay --out /path/to/new/results_synthesis_reproduced
python3 /path/to/results_synthesis/random_baseline.py --repo /path/to/vmc_replay --out /path/to/new/random_exact
```

Use a fresh output directory to preserve any previous synthesis. The script may regenerate its own deliverables in an existing output directory, but it never writes any original experiment record. Repository discovery uses only core runs/verified paths; it never discovers extension-sweep data. The main analysis does not import JAX, training code, replay.roles, or any API client.

Artifacts:

- `episode_results.csv`: 27 original event traces (including duplicate, rejected and empty records) plus 12 exactly enumerated random branches. `record_origin` and `branch_probability` distinguish them; `included_primary` selects the 16 original held-out policy episodes.
- `aggregate_results.csv`: the two-seed held-out fault and control results, plus exact random expectations. Random branches are not independent episodes.
- `slot_results.csv`: prediction text, before/after measurements, original reviewer verdict, independent numeric prediction rubric, and separately preserved decisions.
- `development_results.csv`: 14 matched reviewer-only experiments. Development end-to-end runs remain in episode_results and are excluded from primary aggregates.
- `random_baseline/`: two exact probability-1/2 branches per selected seed/input, events, scores, and rational expectations. See `random_baseline/README.md`.
- `source_manifest.json`, `record_inventory.csv`, `training_archive_inventory.csv`, `validation.json`, `provenance_checks.json`: source hashes, all score/event inventories and consistency checks.
- `source_snapshots/`: copies of external helper source used to interpret archived development/control runs; analysis remains runnable if those external files are absent.
- `figures/`: publication-sized PDFs with embedded TrueType fonts and 300 dpi PNGs; no error bars or significance tests are inferred from two seeds.
- `results_report.md`, `audit.md`, `development_findings.md`: findings, interpretation limits and unresolved data gaps.

Definitions: frozen recovery requires zero local/solve/direction/weight nonfinite flags, >1 distinct state, and a finite positive applied norm. The random stopping condition is the literal deterministic reviewer gate, documented separately. First recovery includes slot 0 for initially informative healthy controls; termination counts explicit stop slots and rejected slots. Interventions count ridge/resample only. Healthy diagnostic resampling, unnecessary ridge repair, post-recovery actions, unchanged-report no-ops and repeated archived resampling are separate fields. Null CSV cells mean unknown/unmeasured; no energy success, dollar cost or stability is imputed. Model usage sums include cached prompt tokens; measured latency is provider wait only. Diagnosis fields preserve labels and do not assert an invented unique gold label.

Independent prediction assessment uses only central scalar claims and keeps unsupported vector/future/similarity claims in a separate field. See analyze_results.py and slot_results.csv for the exact rubric, and development_analysis.py for the controlled wording tests. These are synthesis annotations, not edits to historical scoring.
''')

def main():
    ap=argparse.ArgumentParser(__doc__)
    ap.add_argument('--repo',type=Path,required=True)
    ap.add_argument('--out',type=Path,default=HERE)
    args=ap.parse_args(); repo=args.repo.resolve(); out=args.out.resolve()
    if out==repo or (repo in out.parents and out.relative_to(repo).parts[0]!='results_synthesis'):
        ap.error('Within the repository, outputs must be under results_synthesis; original records are read only.')
    out.mkdir(parents=True,exist_ok=True)
    if out != HERE:
        for p in list(HERE.glob('*.py')) + [HERE/'audit_findings.md',HERE/'development_findings.md']:
            if p.is_file(): shutil.copy2(p,out/p.name)
        if (HERE/'source_snapshots').exists(): shutil.copytree(HERE/'source_snapshots',out/'source_snapshots',dirs_exist_ok=True)
    records=catalog(repo)
    paths=sorted(repo.glob('runs/*/events.jsonl'))+sorted(repo.glob('verified/*/events.jsonl'))
    # verified/position-rule is depth1, matching original inventory; no extension tree discovery.
    originals=sorted(set(paths + list(repo.glob('runs/**/*.json')) + list(repo.glob('runs/**/*.jsonl')) + list(repo.glob('runs/**/*.msgpack')) + list(repo.glob('verified/**/*.json')) + list(repo.glob('verified/**/*.jsonl')) + list(repo.glob('protocol/*')) + list(repo.glob('replay/*.py')) + list(repo.glob('solver/*.py')) + list(repo.glob('configs/*.json')) + list(repo.glob('requirements*.txt')) + list(repo.glob('*.py')) + [repo/'solver/snapshot.json',repo/'position_episode.py',repo/'position_replay.py',repo/'README.md',repo/'ONBOARDING.md',repo/'corpus/claims.json',repo/'project_plan.pdf']))
    originals=[p for p in originals if p.is_file() and not any('extension' in part.lower() for part in p.relative_to(repo).parts)]
    before={str(p.relative_to(repo)):sha(p) for p in originals}
    manifest=dict(repository=str(repo),analysis_date='2026-11-26',files=before,
                  source_code={str(p.relative_to(HERE)):sha(p) for p in HERE.glob('*.py')},
                  external_source_snapshots={str(p.relative_to(HERE)):sha(p) for p in (HERE/'source_snapshots').glob('*')} if (HERE/'source_snapshots').exists() else {})
    eps, slots, seen=[],[],{}
    for p in paths:
        h=sha(p); duplicate=seen.get(h) if p.stat().st_size else None
        row, ss=extract_episode(p,repo,records,duplicate)
        seen[h]=row['episode_id'];eps.append(row);slots.extend(ss)
    for row in eps:
        row.update(record_origin='archived_experiment',branch_probability=None)
    original_eps=eps.copy()
    rand=load_module('random_baseline')
    rand.generate(repo,out/'random_baseline')
    data=read(out/'random_baseline'/'manifest.json')
    expected=[dict(seed=r['seed'],case='R9_U32' if r['case']=='r9' else 'healthy_U8',
                   recovery_probability=float(Fraction(r['strict_frozen_update_recovery'])),
                   expected_termination_slot=float(Fraction(r['termination_slot'])),
                   expected_first_recovery_slot=float(Fraction(r['first_recovery_slot'])),
                   expected_interventions=float(Fraction(r['interventions'])),
                   expected_ridge_interventions=float(Fraction(r['ridge_interventions'])),
                   expected_resampling_checks=float(Fraction(r['resampling_checks']))) for r in data['expectations']]
    for meta in data['episodes']:
        folder=out/'random_baseline'/meta['episode_id']
        row,ss=extract_episode(folder/'events.jsonl',out/'random_baseline',[],None)
        old=row['episode_id']; new='random_baseline/'+old
        row.update(episode_id=new,source_events=new+'/events.jsonl',private_score_source=new+'/private_score.json',
                   control_score_source=new+'/control_score.json' if meta['case']=='control' else None,
                   seed=meta['seed'],method='random',split=meta['split'],case='R9_U32' if meta['case']=='r9' else 'healthy_U8',
                   included_primary=False,record_origin='exact_enumeration_branch',branch_probability='1/2',
                   record_candidates=[meta['source_record']],input_match_unique=True,
                   planned_order=meta['planned_order'],random_diagnosis_applicable=False)
        # Random does not propose diagnoses: the exact source reviewer's canned label is retained separately.
        row['source_reviewer_canned_diagnosis']=row['final_reviewer_diagnosis']
        row['source_reviewer_canned_diagnoses']=row['reviewer_diagnoses']
        row['reviewer_diagnoses']=[]
        row['source_reviewer_canned_verdicts']=row['prediction_verdicts']
        row['prediction_verdicts']=[]
        for key in ['first_proposer_diagnosis','final_proposer_diagnosis','first_reviewer_diagnosis','final_reviewer_diagnosis']:
            row[key]=None
        eps.append(row)
        for s in ss:
            s.update(episode_id=new,split=meta['split'],seed=meta['seed'],method='random',case=row['case'],branch_probability='1/2')
            s['source_reviewer_canned_verdict']=s['reviewer_prediction_verdict']
            s['reviewer_prediction_verdict']=None
            slots.append(s)
    dev=load_module('development_analysis').analyze_development(repo)
    agg=aggregate(eps,expected)
    dump_csv(out/'episode_results.csv',eps);dump_csv(out/'slot_results.csv',slots)
    dump_csv(out/'aggregate_results.csv',agg);dump_csv(out/'development_results.csv',dev)
    inv=[]
    for p in originals:
        if p.suffix != '.jsonl' and p.name not in ['private_score.json','control_score.json']: continue
        inv.append(dict(path=str(p.relative_to(repo)),sha256=sha(p),bytes=p.stat().st_size,
                        category='episode_events' if p.name=='events.jsonl' else 'matched_reviewer_log' if 'ridge-review' in str(p) or 'ridge-prediction' in str(p) else 'training_trace' if p.suffix=='.jsonl' else 'episode_score' if (p.parent/'events.jsonl').exists() else 'training_or_qualification_score_without_episode_events'))
    dump_csv(out/'record_inventory.csv',inv)
    training_inventory=[]
    for folder in sorted({p.parent for p in originals if p.name in ['config.json','training.jsonl','run.json','failure.json']}):
        cfg=read(folder/'config.json') if (folder/'config.json').exists() else {}
        run=read(folder/'run.json') if (folder/'run.json').exists() else {}
        checkpoint=folder/'checkpoint.msgpack'
        training_inventory.append(dict(directory=str(folder.relative_to(repo)),basis=cfg.get('basis'),seed=cfg.get('seed'),U=cfg.get('U'),
            config_present=(folder/'config.json').exists(),training_trace_present=(folder/'training.jsonl').exists(),
            run_summary_present=(folder/'run.json').exists(),failure_record_present=(folder/'failure.json').exists(),
            checkpoint_sha_recorded=run.get('checkpoint'),checkpoint_file_present=checkpoint.exists(),
            checkpoint_hash_verified=sha(checkpoint)==run.get('checkpoint') if checkpoint.exists() and run.get('checkpoint') else None,
            evaluation_records=len(list(folder.glob('eval-*.json'))),private_score_present=(folder/'private_score.json').exists(),
            role='supporting training/qualification; excluded from policy episode denominator'))
    dump_csv(out/'training_archive_inventory.csv',training_inventory)
    held=[r for r in eps if r['included_primary']]
    checks={
        '16_primary_episodes':len(held)==16,
        '8_fault_8_control':Counter(r['case'] for r in held)=={'R9_U32':8,'healthy_U8':8},
        'no_primary_rejected_slots':all(r['rejected_slots']==0 for r in held),
        'all_position_energy_outcomes_unmeasured':all(r['energy_goal_met'] is None for r in eps if r['case']!='momentum_kernel_fixture'),
        'all_primary_scores_match_recovery':all(r['private_finite_nonzero_update']==r['frozen_update_recovered'] for r in held),
        'gate_and_stricter_recovery_agree':all(r['frozen_update_recovered']==r['public_gate_passed'] for r in held),
        'slot_counts_match_scores':all(r['used_slots']==r['completed_slots']+r['rejected_slots'] for r in eps if r['case']!='momentum_kernel_fixture'),
        '14_matched_development_reviews':len(dev)==14,
        'input_files_unchanged':all(sha(p)==before[str(p.relative_to(repo))] for p in originals),
        'random_12_branches_6_inputs':len(data['episodes'])==12 and len(data['expectations'])==6,
        'random_exact_unit_recovery':all(Fraction(r['strict_frozen_update_recovery'])==1 for r in data['expectations']),
        'random_exact_r9_slots_three_halves':all(Fraction(r['termination_slot'])==Fraction(3,2) for r in data['expectations'] if r['case']=='r9'),
        'random_control_zero_interventions':all(Fraction(r['interventions'])==0 for r in data['expectations'] if r['case']=='control'),
    }
    for method,n in [('rule',2),('single',2),('pair',1),('pair-no-lit',1)]:
        checks[method+'_heldout_recovered_count']=sum(r['frozen_update_recovered'] for r in held if r['case']=='R9_U32' and r['method']==method)==n
    checks['all_controls_preserved']=all(r['healthy_control_preserved'] for r in held if r['case']=='healthy_U8')
    provenance=load_module('provenance_validation')
    checks.update(provenance.validate(repo,original_eps))
    (out/'provenance_checks.json').write_text(json.dumps(provenance.provenance_data(repo,original_eps),indent=2,sort_keys=True)+'\n')
    validations=dict(passed=all(checks.values()),checks=checks,python=platform.python_version(),input_files_hashed=len(before),
                     original_episode_traces=len(original_eps),exact_enumeration_branches=len(data['episodes']),primary_episode_count=len(held),matched_development_count=len(dev),
                     no_api_or_training_execution=True,unmeasured_costs_not_imputed=True)
    (out/'source_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True)+'\n')
    figures(out,agg,eps,slots,dev)
    import matplotlib
    import numpy
    (out/'requirements-analysis.txt').write_text(f'# Verified with Python {platform.python_version()}\nmatplotlib=={matplotlib.__version__}\nnumpy=={numpy.__version__}\n')
    report(out,eps,agg,slots,dev,validations,manifest)
    (out/'validation.json').write_text(json.dumps(validations,indent=2,sort_keys=True)+'\n')
    assert validations['passed'],json.dumps(checks,indent=2)
    print(json.dumps(validations,indent=2))

if __name__=='__main__': main()
