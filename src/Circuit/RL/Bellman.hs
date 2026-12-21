-- | Bellman backup and discounted return as 'Circuit.Prob' composition.
--
-- A value function is a continuation; a one-step backup is the composition of
-- three 'PureProb' morphisms — reward at the current state, discount, then a
-- deterministic transition to the next state — applied to that continuation.
-- The n-step discounted return is the same morphism composed n times.
--
-- Nothing here is specific to a policy, an environment or a training loop: the
-- caller supplies the reward function and the deterministic step. Stochastic
-- transitions belong in a 'Circuit.Prob' kernel supplied by the caller; this
-- module only fixes the composition order.
module Circuit.RL.Bellman
  ( -- * Building blocks
    scoreBy,
    rewardScore,
    discount,
    transition,

    -- * Bellman backup
    bellman,
    backup,
    discountedReturn,
  )
where

import Circuit.Category (id, (.))
import Circuit.Prob (PureProb, embed, pureToProb, runPureProb, score)
import Prelude hiding (id, (.))

-- $setup
-- >>> import Circuit.RL.Bellman
-- >>> import Prelude hiding (id, (.))

-- | State-dependent score modality: the continuation receives the input
-- alongside its value, so the payload can affect the scalar.
--
-- >>> let f v = v + 1 :: Double
-- >>> runPureProb (scoreBy (\_ v -> f v)) (\_ -> 0) ((), ())
-- 1.0
scoreBy :: (a -> r -> r) -> PureProb r a a
scoreBy f = pureToProb $ \k (x, a) -> f a (k (x, a))

-- | Add a reward that depends on the current state.
rewardScore :: (Num r) => (s -> r) -> PureProb r s s
rewardScore f = scoreBy (\s v -> f s + v)

-- | Scale the future value by a discount factor.
discount :: (Num r) => r -> PureProb r s s
discount gamma = score (gamma *)

-- | Move to the next state by a deterministic transition.
transition :: (a -> s -> s) -> a -> PureProb r s s
transition step a = embed (step a)

-- | One Bellman backup for a fixed action as reward, then discount, then
-- transition. 'Circuit.Category' composition is contravariant on
-- continuations, so the written order is the operational order.
bellman :: (Num r) => (s -> r) -> (a -> s -> s) -> r -> a -> PureProb r s s
bellman reward step gamma a =
  transition step a . discount gamma . rewardScore reward

-- | Apply one backup to a value continuation at a state.
--
-- >>> let step d s = s + d
-- >>> let reward = fromIntegral :: Int -> Double
-- >>> backup reward step 0.5 2 reward 3
-- 5.5
backup :: (Num r) => (s -> r) -> (a -> s -> s) -> r -> a -> (s -> r) -> s -> r
backup reward step gamma a v s =
  runPureProb (bellman reward step gamma a) (\(_, s') -> v s') ((), s)

-- | The n-step discounted return as the backup composed n times, evaluated
-- against the zero continuation.
--
-- >>> let step d s = s + d
-- >>> let reward = fromIntegral :: Int -> Double
-- >>> discountedReturn reward step 0.5 2 1 0
-- 0.5
discountedReturn ::
  (Num r) =>
  (s -> r) ->
  (a -> s -> s) ->
  r ->
  Int ->
  a ->
  s ->
  r
discountedReturn reward step gamma n a s =
  runPureProb (foldr (.) id (replicate n (bellman reward step gamma a))) (const 0) ((), s)
