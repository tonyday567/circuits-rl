-- | Analytic expectations for one Gaussian-policy, quadratic-reward example.
--
-- These are not sample estimators. Nothing here samples an action, consumes a
-- trajectory, represents a policy distribution, or differentiates a program.
-- Each function evaluates the exact expectation of one gradient estimator for
-- @a ~ N(θ, σ²)@ with reward @R(a) = -(a - a_target)²@, where both derivations
-- reduce to @∇J = -2(θ - a_target)@:
--
-- * @analyticScoreGrad@ is the expectation of the score-function
--   (REINFORCE) term @R(a)·∇_θ log π(a)@;
-- * @analyticPathwiseGrad@ is the expectation of the reparametrised term
--   @∂R/∂a · ∂a/∂θ@ with @a = θ + σε@;
-- * @analyticPolicyGrad@ is @∇J@ read directly off @J(θ)@.
--
-- Their agreement checks the algebra of the two estimator axes. Sampling
-- behaviour, estimator variance, and any automatic-differentiation carrier are
-- a separate witness (see @rl-policy-gradient-witness@ in
-- @loom/circuits-rl.md@); the removed local @Dual@ carrier was neither used
-- here nor a client of it, and 'Circuit.Diff.Jet' / 'Circuit.Diff' already own
-- that ground.
module Circuit.RL.Estimator
  ( analyticScoreGrad,
    analyticPathwiseGrad,
    analyticPolicyGrad,
  )
where

import Prelude

-- | The k-th central moment @E[(a-μ)^k]@ for @a ~ N(μ, σ²)@. Symmetric
-- Gaussians have vanishing odd moments; even moments are
-- @E[z^(2m)] = σ^(2m)·(2m-1)!!@.
--
-- >>> gaussMoment 0.5 0
-- 1.0
--
-- >>> gaussMoment 0.5 2
-- 0.25
gaussMoment :: Double -> Int -> Double
gaussMoment sigma k
  | odd k = 0
  | otherwise =
      let sigmaSq = sigma * sigma
          doubleFact n = product [n, n - 2 .. 2]
       in (sigmaSq ** fromIntegral (k `div` 2)) * fromIntegral (doubleFact (k - 1))

-- | Expected score-function (REINFORCE) gradient for @N(θ, σ²)@ and
-- @R(a) = -(a - a_target)²@.
--
-- With @z = a-θ@ and @δ = θ-a_target@:
--
-- @
--   R(a)·(a-θ)/σ² = -(z+δ)²·z/σ² = -(z³ + 2δz² + δ²z)/σ²
--   E[·] = -(E[z³] + 2δ·E[z²] + δ²·E[z])/σ² = -2δ
-- @
--
-- >>> analyticScoreGrad 3.0 0.5 1.0
-- -4.0
analyticScoreGrad :: Double -> Double -> Double -> Double
analyticScoreGrad theta sigma aTarget =
  let sigmaSq = sigma * sigma
      delta = theta - aTarget
      cubicTerm = gaussMoment sigma 3
      quadTerm = 2 * delta * gaussMoment sigma 2
      linearTerm = delta * delta * gaussMoment sigma 1
   in -((cubicTerm + quadTerm + linearTerm) / sigmaSq)

-- | Expected pathwise (reparametrisation) gradient for @N(θ, σ²)@.
--
-- @∂R/∂θ = -2(θ+σε-a_target)·1@, so the expectation is @-2(θ-a_target)@
-- because @E[ε] = 0@.
--
-- >>> analyticPathwiseGrad 3.0 0.5 1.0
-- -4.0
analyticPathwiseGrad :: Double -> Double -> Double -> Double
analyticPathwiseGrad theta sigma aTarget =
  (-(2 * theta)) + (2 * aTarget) + (-(2 * sigma * gaussMoment 1 1))

-- | @∇J@ for @J(θ) = E[R(a)] = -(σ² + (θ-a_target)²)@, i.e. @-2(θ-a_target)@.
--
-- >>> analyticPolicyGrad 3.0 0.5 1.0
-- -4.0
analyticPolicyGrad :: Double -> Double -> Double -> Double
analyticPolicyGrad theta _sigma aTarget = -(2 * (theta - aTarget))
