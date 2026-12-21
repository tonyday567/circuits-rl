# circuits-rl

Reinforcement learning through the circuits substrate.

A value function is a continuation, Bellman backup is composition in `Prob`,
and the discounted return is that backup composed n times.

## library

- `Circuit.RL.Bellman` — `scoreBy`, `rewardScore`, `discount`, `transition`,
  `bellman`, `backup`, `discountedReturn`: one composition kernel, polymorphic
  in the scalar and in the deterministic step.
- `Circuit.RL.Estimator` — the analytic expectations of the score-function
  (REINFORCE) and pathwise gradients for one Gaussian policy with quadratic
  reward. They are oracle identities, not sample estimators: nothing samples,
  consumes a trajectory, or differentiates a program.

## executables

`circuits-rl-axioma` holds the concrete witnesses: a four-state gridworld with
direct Bellman recurrences and closed-form returns as independent references,
the `Prob`-composed versions of the same quantities, a min-plus shortest-path
chain, and the POMDP/MDP machine shapes.

Cards and open work: `~/coffee/loom/circuits-rl.md`.
