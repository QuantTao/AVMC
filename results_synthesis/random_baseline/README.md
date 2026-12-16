# Exact random-order baseline

This is a standalone offline replacement for the unavailable ~/Downloads/position_random_baseline.py.
It enumerates both complete ridge/resample permutations with probability 1/2 each,
without replacement. It never samples a policy RNG, calls a model, or executes a solver.

The observation gate is exactly the deterministic reviewer in position_episode.py:
`nonfinite_solve == 0 and distinct_states > 1 and (applied_update_norm or 0) > 0`.
An initially passing healthy report causes an explicit stop at slot 1. Otherwise,
the next action from the planned order is applied, its archived observation is
reviewed, and the policy terminates immediately when the gate passes. No unused
action is charged. A separate stricter assessment checks all four finite flags.

R9 per seed: resample-first recovers/terminates in slot 1; ridge-first in slot 2.
Thus exact E[first recovery]=E[termination]=3/2, E[ridge]=1/2, E[resample]=1,
and recovery probability=1. Healthy controls: first informative slot=0,
termination slot=1, interventions=0, preservation probability=1.
These are exact expectations conditional on the archived observations, not
empirical estimates of success across random seeds or subsequent training.

The source reviewer's canned linear_solve/fixed label is retained, including on
healthy stop; it is not a diagnosis produced by random search. Predictions and
prediction-verdict correctness are not applicable. Each branch records planned
order, realized actions, public and stricter gates, original input hashes, events,
scores and probability numerator/denominator. manifest.json and
exact_expectations.csv contain exact rational values plus decimal convenience
columns. Enumerated branches are not independent experimental replications.
