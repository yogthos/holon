# Transition-Parameter Novelty and Observation-Reactive EFE

> Replaced: the policy tree described here conditioned the wrong state on outcomes and counted
> pruned futures as free (#24). `holon.agent.efe-sweep` does what it was meant to do, by sweeping
> values backwards and planning only the next few steps on beliefs (#45).

## Intent

Issue #6 makes transition learning valuable in its own right and lets multi-step plans react to the observations they predict. The change belongs in the existing prepared-model and EFE rollout path so runtime and hierarchical callers share the same math.

## Goals

- Compute expected information gain for action-conditioned transition Dirichlet rows using the existing validated digamma implementation.
- Keep outcome novelty, transition novelty, their aggregate, weights, and auxiliary linear terms explicit in traces.
- Condition every continuation belief on the predicted flat or joint-factored observation with exact Bayes updates.
- Select continuation actions independently in observation branches and weight their values by predicted observation probability.
- Make reactive planning available with `:reactive? true`; open-loop stays the default until issue #24 is fixed.
- Preserve deterministic behavior, exact one-step EFE identities, bounded planning, EDN-safe values, and snapshot parity.

## Non-goals

- No sampled beliefs, RNG-dependent planning, neural likelihood approximation, or new generative-model family.
- No change to the one-step risk/ambiguity identity or to the policy-fusion API.
- No unbounded enumeration contract for large factored observation products.

## Approaches considered

1. **Joint-outcome policy trees (selected).** Enumerate flat or joint-factored observations, Bayes-update each resulting belief, and use expectimax: minimize over actions and take probability-weighted expectations over observations. Deterministic beam limits bound retained work. Small models are exact when all branches fit.
2. Deterministic posterior particles. This scales to larger products but produces approximate values and additional seeded state; rejected for this PR.
3. Root-only reaction. This is cheaper but leaves deeper continuations open-loop; rejected because the acceptance case requires reactive multi-step policies.

The user selected joint-outcome policy trees and default-reactive runtime behavior.

## Transition novelty

Add `belief/transition-row-alphas`, mirroring outcome and modality alpha accessors and respecting the model's ordinary prior. Add `efe-math/transition-dirichlet-row-novelty` using `dirichlet-novelty-value`. A step's transition novelty is the current-belief-weighted sum over source-state rows.

Prepared models cache transition novelty beside transition matrices and outcome novelty. Incremental row-cache updates refresh both.

Trace terms are:

- `:outcome-novelty`: the existing flat or modality-aggregated outcome parameter gain.
- `:transition-novelty`: the new transition parameter gain.
- `:parameter-novelty`: their sum for consumers that want one aggregate.
- `:transition-novelty-weight`: an independent finite non-negative option, default `1.0`; `:parameter-novelty-weight` continues to weight outcome novelty.

The total subtracts each raw novelty term times its own weight. Costs, intrinsic bonuses, risk penalties, top-down potentials, and anti-dwell terms remain additive extensions outside `:efe`, whose latent identity is unchanged. Cold-start, deterministic-row, and zero-evidence cases remain finite and do not disable information gain.

## Reactive rollout

For action `a`, prior belief `b`, and predicted next belief `b-next`, a flat observation has posterior

`q(s' | o,a,b) ∝ b-next(s') * P(o | s',a)`, normalized over states.

Its branch probability is the matching entry in the existing predictive outcome distribution. For factored models, enumerate the Cartesian product of modality outcomes and use the existing conditional-independence joint likelihood product. Exclude zero-probability branches and deterministic numerical underflow; deterministic rows yield one branch.

At each depth, evaluate each legal action's immediate EFE, then recursively choose the best legal continuation separately in every retained observation branch. The action's continuation value is the sum of branch probability times branch value, discounted with the existing gamma/duration rules. This is expectimax over an observation-conditioned policy tree.

Reactive planning was designed as the default. It ships opt-in with `:reactive? true`, because it disagrees with exact enumeration and is much slower on factored models (issue #24). Open-loop remains the default until then.

### Bounds and determinism

- `:beam-width` bounds retained action nodes across the whole path set at each depth. Forward pruning uses immediate scores; backward evaluation computes exact values within that retained tree and drops observation paths with no retained continuation instead of treating them as zero-cost.
- `:observation-beam-width` is a positive integer defaulting to 32. Retain highest-probability joint observations with deterministic observation-value tie-breaking and renormalize retained probabilities. Record retained mass so approximation is visible. Models with at most 32 positive branches are exact.
- Enumeration and ties are deterministic. No RNG is introduced.

The 32-branch default is a builder call: it covers the project's small factored models exactly while preventing unrestricted Cartesian growth. A caller can raise it for exact larger brute-force comparisons.

## Results and compatibility

Preserve the existing candidate score API and the primary maximum-probability path in `:continuation` and `:trace`. Add a recursive `:policy` / observation-branch trace containing each observation, probability, posterior belief, selected continuation action, value, and retained mass. Mark rollout method/planning mode as reactive so open-loop and reactive telemetry cannot be confused.

Expose the new novelty fields in per-step terms, trace projections, and existing telemetry without removing current keys. `step-efe` and prepared predictive callers receive transition novelty even when they do not request a reactive rollout. The sparse semi-Markov option planner also receives these terms. Its independent transition and outcome statistics do not identify a nontrivial joint observation/state posterior, so this PR does not invent reactive branches for that separate planner.

## Verification

- Brute-force Dirichlet posterior-entropy comparisons for transition novelty, including zero evidence and deterministic rows.
- Cold-start action selection that disambiguates transition dynamics with equal immediate payoff; novelty decreases after evidence.
- Exact hand-computed Bayes posteriors and observation probabilities for flat and factored models.
- A horizon-two-or-longer canary whose optimal continuation differs after different observations.
- Branch-value weighting, zero-probability exclusion, deterministic rows, observation-beam renormalization, open-loop compatibility, and deterministic repeated rollout.
- End-to-end runtime use of reactive selection and the new trace terms.
- Legacy benchmark arms explicitly use `:reactive? false` and zero transition-novelty weight where required to preserve their prior algorithm; new inference uses the new defaults.
- `jolt test` and `jolt bench-test` pass.

## Builder check

The implementation must not average continuation actions across observation branches or reuse a root-only action duration at deeper states. It must not count the same observation's immediate EFE once per branch: immediate EFE is evaluated before the branch expectation, and only continuation values are probability-weighted. No open design questions remain.
