module Main where

import Circuit.RL.Estimator
import Example.GridWorld
import Prelude hiding (id, (.))

approx :: Double -> Double -> Bool
approx x y = abs (x - y) < 1e-9

check :: String -> Bool -> IO Bool
check name ok = do
  putStrLn $ (if ok then "PASS " else "FAIL ") ++ name
  pure ok

main :: IO ()
main = do
  results <-
    sequence
      [ check "GridWorld step deterministic" $
          step R S0 == S1 && step L S0 == S0 && step R S2 == Goal,
        check "GridWorld reward" $
          reward S0 == -1 && reward Goal == 10,
        check "GridWorld valueIter 0 is zero" $
          valueIter 0 0.9 S0 == 0,
        check "GridWorld valueIter 1" $
          valueIter 1 0.9 S0 == -1,
        check "GridWorld valueIter 2" $
          approx (valueIter 2 0.9 S0) (-1.9),
        check "GridWorld optimal policy points right" $
          optimalPolicy 0.9 (valueIter 10 0.9) S0 == R
            && optimalPolicy 0.9 (valueIter 10 0.9) S1 == R
            && optimalPolicy 0.9 (valueIter 10 0.9) S2 == R,
        check "GridWorld backupP agrees with bellmanPolicy" $
          approx
            (backupP 0.9 R (valueIter 5 0.9) S1)
            (bellmanPolicy 0.9 R (valueIter 5 0.9) S1),
        check "GridWorld Prob composition is Bellman backup" $
          let v = valueIter 4 0.9
           in all
                ( \s ->
                    approx (backupP 0.9 L v s) (bellmanPolicy 0.9 L v s)
                      && approx (backupP 0.9 R v s) (bellmanPolicy 0.9 R v s)
                )
                [S0, S1, S2, Goal],
        check "Discount oracle: 4-step from S0 exact" $
          discountedReturn 0.5 R 4 S0 == -0.5
            && closedFormReturn 0.5 R 4 S0 == -0.5,
        check "Discount oracle: Prob == closed form, all n<=5, all states" $
          all
            (\(n, s) -> discountedReturn 0.5 R n s == closedFormReturn 0.5 R n s)
            [(n, s) | n <- [1 .. 5], s <- [S0, S1, S2, Goal]],
        check "Discount oracle: hand values match closed form" $
          closedFormReturn 0.5 R 1 S0 == -1
            && closedFormReturn 0.5 R 2 S0 == -1.5
            && closedFormReturn 0.5 R 3 S0 == -1.75
            && closedFormReturn 0.5 R 4 S0 == -0.5,
        check "GridWorld min-plus shortestPath 0" $
          isInfinite (shortestPath 0 S0),
        check "GridWorld min-plus shortestPath hand values" $
          let d0 = shortestPath 1 S0
              d1 = shortestPath 2 S0
              d2 = shortestPath 3 S0
              d3 = shortestPath 3 Goal
           in isInfinite d0 && isInfinite d1 && approx d2 3 && d3 == 0,
        check "GridWorld Moore (,) (Prob) typechecks" $
          length [valueIterSystem 0 0.9 S0, valueIterSystem 0 0.9 Goal] == 2,
        check "GridWorld Moore (,) backup matches direct VI" $
          let v = valueIter 4 0.9
           in all
                (\s -> approx (bellmanSystem 0.9 v s) (bellmanOpt 0.9 v s))
                [S0, S1, S2, Goal],
        check "GridWorld Moore (,) VI matches direct VI" $
          all
            (\s -> approx (valueIterSystem 4 0.9 s) (valueIter 4 0.9 s))
            [S0, S1, S2, Goal],
        -- ---------------------------------------------------------------------
        -- MDP / POMDP interface shape oracles
        -- ---------------------------------------------------------------------
        check "MDP Moore (,) uses Uniform Action (State, Double)" $
          mdpCheck R S0 S1 (-1.0)
            && mdpCheck R S1 S2 (-1.0)
            && mdpCheck R S2 Goal (-1.0)
            && mdpCheck L S1 S0 (-1.0),
        check "POMDP Moore (,) uses Uniform Action (State, Observation)" $
          pomdpCheck R S0 S1 Near
            && pomdpCheck R S1 S2 Near
            && pomdpCheck R S2 Goal AtGoal
            && pomdpCheck L S1 S0 Far,
        -- ---------------------------------------------------------------------
        -- Analytic estimator expectations: score (REINFORCE) == pathwise == dJ
        -- ---------------------------------------------------------------------
        check "score expectation == closed form at theta=3, sigma=0.5, a_target=1" $
          analyticScoreGrad 3.0 0.5 1.0 == analyticPolicyGrad 3.0 0.5 1.0,
        check "pathwise expectation == closed form at theta=3, sigma=0.5, a_target=1" $
          analyticPathwiseGrad 3.0 0.5 1.0 == analyticPolicyGrad 3.0 0.5 1.0,
        check "score == pathwise at theta=3, sigma=0.5, a_target=1" $
          analyticScoreGrad 3.0 0.5 1.0 == analyticPathwiseGrad 3.0 0.5 1.0,
        check "closed form exact: dJ(theta=3, a_target=1) = -4" $
          analyticPolicyGrad 3.0 0.5 1.0 == -4.0,
        check "score / closed form sweep over theta in [0, 10]" $
          all
            (\theta -> analyticScoreGrad theta 0.5 1.0 == analyticPolicyGrad theta 0.5 1.0)
            [0, 0.5, 1, 2, 3, 5, 7, 10],
        check "pathwise / closed form sweep over theta in [0, 10]" $
          all
            (\theta -> analyticPathwiseGrad theta 0.5 1.0 == analyticPolicyGrad theta 0.5 1.0)
            [0, 0.5, 1, 2, 3, 5, 7, 10],
        check "score independent of sigma" $
          all
            (\sigma -> analyticScoreGrad 3.0 sigma 1.0 == analyticPolicyGrad 3.0 sigma 1.0)
            [0.1, 0.25, 0.5, 1.0, 2.0],
        check "pathwise independent of sigma" $
          all
            (\sigma -> analyticPathwiseGrad 3.0 sigma 1.0 == analyticPolicyGrad 3.0 sigma 1.0)
            [0.1, 0.25, 0.5, 1.0, 2.0],
        check "score / pathwise sweep (theta, sigma) cross" $
          all
            ( \(theta, sigma) ->
                analyticScoreGrad theta sigma 1.0 == analyticPathwiseGrad theta sigma 1.0
            )
            [(theta, sigma) | theta <- [0, 1, 2, 3], sigma <- [0.1, 0.5, 1.0]]
      ]
  if and results
    then putStrLn "\nAll tests passed."
    else error "Some tests failed."
