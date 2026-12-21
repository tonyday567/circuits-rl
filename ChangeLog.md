# Changelog for circuits-rl

## 0.2.0.0 -- 2026-12-22

* Split the package into one composition kernel (`Circuit.RL.Bellman`) and one
  analytic example (`Circuit.RL.Estimator`); the concrete gridworld, the direct
  Bellman recurrences and the finite-horizon witnesses moved to the executable.
* Remove the unused local `Dual` carrier; `Circuit.Diff.Jet` and `Circuit.Diff`
  already own automatic differentiation.
* Rename the gradient functions to `analyticScoreGrad`, `analyticPathwiseGrad`
  and `analyticPolicyGrad`: they evaluate exact expectations, not samples.
* Remove the private `Semiring`, `Tropical`, `tAdd`/`tMul` and the copied
  finite-state `expectSystem`; the tropical row is a two-line min-plus
  recurrence on `Double` in the example.

## 0.1.0.0 -- 2026-08-01

* Initial gridworld value-iteration oracle.
