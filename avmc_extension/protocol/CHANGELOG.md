# Protocol and gate changelog

## gates-1.0 -> gates-1.1 (2026-11-27, before any live-agent call and before any held-out evaluation)

Reason (development evidence only, seeds 81/91/101, R9/F6 live-training arms): at L=N=6, U/J=32 the trained checkpoints put
0.98-0.99 of their Born weight on the unit-filling configuration (ED: 0.977). Fresh-chain audits therefore contain 6-11 of 16
chains that never move, and a pseudo-inverse or floored solve gives exactly zero updates whenever the batch is a single
configuration. Gate 1.0 failed every such arm on these two criteria alone, which would require artificially high diversity for a
physically concentrated state (explicitly disallowed by the Phase II brief, Sec. 6 F1 and Sec. 10 Level B).

Change: in level_c_public, 'most continuation updates exactly zero' and 'more than 1/4 of fresh chains frozen' are now warnings.
Failures remain: incomplete continuation, level-A failures, undefined fresh-chain SE (all chain means identical), and a sampled
energy more than 2 SE above the simple trial-state bound. The private ED target (delta <= 0.001) is unchanged.

## gates-1.1 -> gates-1.2 (2026-11-27, before the live-agent pilot and before held-out evaluation)

Reason (development evidence, F2 seed 81, 120-step trust-region arm): a finite fresh-chain audit returned E_mc = -165955 J,
far below any physical energy, and gate 1.1 had no check for energies that are too low. Added a rigorous public lower bound,
E >= -2|J|N (the ring kinetic operator's lowest eigenvalue; the interaction term is non-negative), to level_c_public and
public_gate. The bound uses only public system parameters and no ED output.
