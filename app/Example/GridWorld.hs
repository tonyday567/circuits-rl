-- | The circuits-rl example: a four-state chain with exact hand-checkable
-- values, used as an independent reference for the library's 'Prob' kernels.
--
-- Everything here is concrete: one gridworld, deterministic transitions,
-- integer rewards, and closed-form references. It lives beside the axioms
-- rather than in the library because no second client has earned it (see
-- @rl-package-truth@ in @loom/circuits-rl.md@).
module Example.GridWorld
  ( -- * Gridworld
    State (..),
    Action (..),
    step,
    reward,

    -- * Direct value iteration
    bellmanPolicy,
    bellmanOpt,
    valueIter,
    optimalPolicy,

    -- * Prob-composition view
    backupP,
    discountedReturn,

    -- * Closed-form return oracle
    closedFormReturn,

    -- * Min-plus shortest path
    cost,
    shortestPath,

    -- * MDP and POMDP polynomial shapes
    mdpSystem,
    mdpCheck,
    Observation (..),
    observe,
    pomdpSystem,
    pomdpCheck,

    -- * Fused (,) (Prob) view
    bellmanSystem,
    valueIterSystem,
  )
where

import Circuit.Category (Dir, Pos, Uniform)
import Circuit.Channel (Step (Step))
import Circuit.Prob (Prob, pureToProb, runPureProb)
import Circuit.RL.Bellman qualified as Bellman
import Data.Functor.Identity (Identity)
import Data.List (maximumBy)
import Data.Ord (comparing)

-- | A one-dimensional chain of four states; 'Goal' is the absorbing target.
data State = S0 | S1 | S2 | Goal
  deriving stock (Eq, Show, Enum, Bounded, Ord)

-- | Move left or right; edges are clamped.
data Action = L | R
  deriving stock (Eq, Show, Enum, Bounded, Ord)

-- | Deterministic transition.
--
-- >>> step R S0
-- S1
--
-- >>> step L S0
-- S0
--
-- >>> step R S2
-- Goal
step :: Action -> State -> State
step L S0 = S0
step L S1 = S0
step L S2 = S1
step L Goal = Goal
step R S0 = S1
step R S1 = S2
step R S2 = Goal
step R Goal = Goal

-- | State reward: living penalty, goal bonus.
--
-- >>> reward S0
-- -1.0
--
-- >>> reward Goal
-- 10.0
reward :: State -> Double
reward Goal = 10
reward _ = -1

-- | One-step Bellman backup for a fixed deterministic policy.
bellmanPolicy :: Double -> Action -> (State -> Double) -> State -> Double
bellmanPolicy gamma a v s = reward s + gamma * v (step a s)

-- | One-step Bellman optimality backup.
bellmanOpt :: Double -> (State -> Double) -> State -> Double
bellmanOpt gamma v s = max (bellmanPolicy gamma L v s) (bellmanPolicy gamma R v s)

-- | Finite-horizon value iteration from the zero value function.
--
-- >>> valueIter 0 0.9 S0
-- 0.0
--
-- >>> valueIter 1 0.9 S0
-- -1.0
--
-- >>> valueIter 2 0.9 S0
-- -1.9
valueIter :: Int -> Double -> State -> Double
valueIter 0 _ _ = 0
valueIter n gamma s = bellmanOpt gamma (valueIter (n - 1) gamma) s

-- | Greedy policy with respect to a value function.
optimalPolicy :: Double -> (State -> Double) -> State -> Action
optimalPolicy gamma v s = maximumBy (comparing (\a -> bellmanPolicy gamma a v s)) [L, R]

-- ---------------------------------------------------------------------------
-- Prob-composition view
-- ---------------------------------------------------------------------------

-- | Apply the library's 'Prob' Bellman backup to a value function at a state.
backupP :: Double -> Action -> (State -> Double) -> State -> Double
backupP = Bellman.backup reward step

-- | N-step discounted return as the 'Prob' backup composed n times.
--
-- >>> discountedReturn 0.5 R 4 S0
-- -0.5
discountedReturn :: Double -> Action -> Int -> State -> Double
discountedReturn gamma a n s = Bellman.discountedReturn reward step gamma n a s

-- | Closed-form discounted return on a deterministic chain:
-- /Σ_{t=0}^{n-1}/ /γ/^t · reward(step^t(a, s)).
--
-- All terms are exact in 'Double' when /γ/ is a dyadic rational (e.g. 0.5)
-- and rewards are integers.
--
-- >>> closedFormReturn 0.5 R 4 S0
-- -0.5
closedFormReturn :: Double -> Action -> Int -> State -> Double
closedFormReturn gamma a n s =
  sum $ zipWith (*) (map reward states) (iterate (gamma *) 1)
  where
    states = take n $ iterate (step a) s

-- ---------------------------------------------------------------------------
-- Min-plus shortest path
-- ---------------------------------------------------------------------------

-- | Cost of each action: 0 at the goal, 1 elsewhere.
cost :: State -> Double
cost Goal = 0
cost _ = 1

-- | One-step min-plus backup: pay the step cost, then take the cheaper
-- successor. Specialised to 'Double'; a generic scalar client would use
-- numhask's @MinPlus@ rather than a private semiring class.
bellmanTropical :: (State -> Double) -> State -> Double
bellmanTropical v s = minimum [cost s + v (step a s) | a <- [L, R]]

-- | Finite-horizon shortest-path cost to the goal.
--
-- >>> shortestPath 1 S0
-- Infinity
--
-- >>> shortestPath 3 S0
-- 3.0
--
-- >>> shortestPath 3 Goal
-- 0.0
shortestPath :: Int -> State -> Double
shortestPath 0 Goal = 0
shortestPath 0 _ = 1 / 0
shortestPath n s = bellmanTropical (shortestPath (n - 1)) s

-- ---------------------------------------------------------------------------
-- MDP and POMDP polynomial shapes
-- ---------------------------------------------------------------------------

-- | MDP interface: action in, next-state and reward out.
--
-- This matches the instance-table claim that the MDP row uses
-- @Uniform a (s', r)@. The reward is pinned on the current state to match
-- 'bellmanSystem' / 'bellmanOpt'.
mdpSystem :: Step (,) (,) State State (Prob Identity Double) Action (State, Double)
mdpSystem = Step $ pureToProb $ \k (x, (s, d)) ->
  let s' = step d s
   in k (x, (s', (s', reward s)))

-- | Check one deterministic MDP step by continuation.
mdpCheck :: Action -> State -> State -> Double -> Bool
mdpCheck a s expectedS' expectedR =
  runPureProb mdpStep checkCont ((), (s, a)) == 1.0
  where
    Step mdpStep = mdpSystem
    checkCont (_, (_sNext, (s'', r))) =
      if s'' == expectedS' && r == expectedR then 1.0 else 0.0

-- | POMDP observation: coarse location, not the true state.
data Observation = Far | Near | AtGoal
  deriving stock (Eq, Show, Enum, Bounded, Ord)

-- | Coarse observation function.
observe :: State -> Observation
observe S0 = Far
observe S1 = Near
observe S2 = Near
observe Goal = AtGoal

-- | POMDP interface: hidden state carried as a position, external loop
-- is action in / observation out.
--
-- This matches the instance-table claim that the POMDP row uses a
-- state-hiding @Uniform Action (State, Observation)@ interface. The hidden
-- state is exposed as part of the output position and supplies no direction,
-- so the external agent cannot feed it back as input. That is a polynomial
-- shape check, not an observation-hiding witness.
pomdpSystem ::
  Step
    (,)
    (,)
    State
    State
    (Prob Identity Double)
    (Dir (Uniform Action (State, Observation)))
    (Pos (Uniform Action (State, Observation)))
pomdpSystem = Step $ pureToProb $ \k (x, (s, a)) ->
  let s' = step a s
      o = observe s'
   in k (x, (s', (s', o)))

-- | Check one deterministic POMDP step by continuation.
pomdpCheck :: Action -> State -> State -> Observation -> Bool
pomdpCheck a s expectedS' expectedO =
  runPureProb pomdpStep checkCont ((), (s, a)) == 1.0
  where
    Step pomdpStep = pomdpSystem
    checkCont (_, (_sNext, (hidden, obs))) =
      if hidden == expectedS' && obs == expectedO then 1.0 else 0.0

-- | One-step Bellman optimality backup via 'Step (,) (,) (Prob)'.
--
-- The library backup already pays the reward on the current state, so the
-- optimality choice is over actions only.
bellmanSystem :: Double -> (State -> Double) -> State -> Double
bellmanSystem gamma v s = maximum [backupP gamma a v s | a <- [L, R]]

-- | Finite-horizon value iteration using the fused '(,)' runner.
valueIterSystem :: Int -> Double -> State -> Double
valueIterSystem 0 _ _ = 0
valueIterSystem n gamma s = bellmanSystem gamma (valueIterSystem (n - 1) gamma) s
