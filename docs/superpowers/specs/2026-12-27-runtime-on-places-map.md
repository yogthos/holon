# The runtime on places (Task 10): a map of the switch

Where `sensorimotor/runtime.clj` and what it calls read or write the old world
model, what for, and what does that once the runtime runs on
`holon.columns.frames`. Read at `102013d`, with `feat/place-plan` at `ffa34d3`
and `feat/place-recall` at `809c6c6`. A number without a file is a line of
`runtime.clj`. `runtime_pipeline.clj` does not exist yet, Task 7 makes it. What the
runtime calls `:frame-tracker` is a state of `columns/models`. The namespace
`frame_tracker` has nothing to do with the runtime.

**In short**

1. One function learns from a step, `frames/observe-transition`, where
   `models/observe` is called now. What else counts the same step stops: the
   outcomes by look, the table of the regions, the context split, the relevance of
   the senses, the statistics of the consolidation, the levels of the hierarchy and
   the inference.
2. Where the agent is, is a `place-belief`. State numbers, slots, folded names and
   the copies of the table have no successor and need none.
3. What waits until the next look is the signal and what it brought. Whether the
   world tells where the step led makes no difference any more.
4. The plan is that of `place-plan/rollout`. Decision, habit and arbiter go on by
   numbers of actions, so there is one border to translate at.
5. Recall goes by the belief (`hydrate-generative`, `hydrate-belief`). Nobody yet
   writes the episodes in that form, or tells how far to trust them.
6. The queue of steps stays, for the sequence memory. The habit is to learn by
   `distill`.
7. The hierarchy and the inference go. Three things of theirs are still needed:
   goals out of view, what deserves attention, and the cue bits of a look.
8. Missing before anything can be switched: outcomes and endings in
   `observe-transition`, and following without learning (M1, M2, M3).
9. Without a budget the new core takes far too long for a runtime. Once an agent had
   lived 128 moments, each visit that began took 19 to 46 s (section 6, number 1).
10. The name of a place is not enough to keep something by, as one place can show
   several looks (M6). For the same reason the new core can lose its way after a bad
   look, which the runtime does not today (M12).

## 1. The map

*Then* says what does it afterwards:

- **nothing**: it goes, and nobody does it any more
- **there**: on this branch already
- **branch**: done on one of the two branches named above
- **in work**: `frames-at` and `distill`, not on any branch yet
- **M1** to **M12**: missing, section 2 says what it would have to give
- **stays**

*Case* names the cases of section 3 that are about it.

### What is sensed

| | Where | What for | Then | Case |
|---|---|---|---|---|
| S1 | `features/lasting` 2093, 1946-1948 | the look for the map: all senses in one vector, without what only tells of a change | **there**: `:shows {sense look}`, divided by the `:modality` of the blocks as `relevance/parts` does (relevance.clj 36). Which senses tell of the agent itself is found out (`carried`). A sense that is left out counts as one by which nothing came, so one that was shut (`:focus-gate-fn`) can not be told from it | none |
| S2 | `fill-in-sensation` 1728 (2086-2092), `fill-in/finish` 2531-2535 | what the sequence memory foretold stands in for a bad look, for all that comes after it, the map as well | **stays** for the sequence memory. The new map gets what was sensed, as nobody saw what was filled in. It has to weigh a bad look by itself: **M12** | F2 H7 |
| S3 | `relevant-columns` 1711 (2084), `relevant-features` 1719, `cell-counts?` 1676, `learn-relevance` 1795 (2555-2558), `fold-states` 1760 | finds out which senses matter, and folds states that differ in others only | **nothing** for places. Which columns the sequence memory goes by: **M10** | F1 F2 |

### Where the agent is, and what came of the last step

| | Where | What for | Then | Case |
|---|---|---|---|---|
| P1 | `models/observe` 2094-2096, the last look of an episode 1950 | the map learns the step and follows the agent | **there**: `observe-transition` with `:prev-action` as the signal, then `place-belief` | T1-T6 |
| P2 | `frame-plan/observe` 2097-2102, 1951-1952 | what a step brought is counted by the look, in a table beside the map | `:outcome` in the same `observe-transition`: **M1** | T3 C6 |
| P3 | `atlas/whereabouts` 2103-2106, 2542, `:reference-frames-fn` 2411-2413 | which frames the agent is in, for K1 and K3 | **in work**: `frames-at`. Until then the frame in the name of the likeliest place | none |
| P4 | `observation-state-id` (hierarchical_inference_model.clj 23), 271-318, 387 | what the present state is called, by a function of the agent, the world, or the scope | **there**: `place-belief`. A name that the world tells is kept with the moment when it was told, `{name moment}`, and `place-ref` says which place that is | T5 T6 |
| P5 | slots: 275-283, 324-385, 434-448 (2143), 557-571, 670-680, 1447-1463 (2414), 1616-1633, 2153, `grounding.clj` 22-455 | each name has a slot in the table. If all are taken two states are folded into one | **nothing**. There are as many places as the evidence tells, and what turns out to be one is found by any of its names (`place-ref`) | T2 T6 F1 |
| P6 | a step still open: 2246-2258, 2282-2296, 2300-2315, 2515-2517, closed by `close-grounding-pending` 407 (2135-2142), dropped by `unseen-next?` 2271 | the step waits, by name and slot, until it is seen where it led | **nothing** but the signal and the outcome waits. That the world tells the next state is no other case | T1 T2 T3 |
| P7 | `resolve-context` 1684 (2117), `close-context` 1748 (2530) | what looks the same is several states, by what the sequence memory has of the way there | **there**: the readings of `place-belief`. Nothing is counted for it. What else hangs on `:context-split?` stays: S2, and that the scope goes by the features (860) | F1 H1 |
| P8 | 217-220, `rst/commit` (2352, region/state.clj 2440-2493), `commit-transition` 1869 (2355-2356) | counts by number where actions led and what they brought | **nothing**. The event of the regions has no `:action-transition` any more. Their channels, calibration and heads stay | T1 T4 |
| P9 | 349-357, 1125-1132, 2189-2197, 2297-2299, 2378-2380, 2478-2483 | the copies of that table in `:regions`, `:beliefs` and the inference | **nothing** | T4 |
| P10 | `absorb-terminal-transition` 1879 (2357-2358), 297-303 | nothing follows an ending, and it stays as good or bad as it was | **M2** | T3 |
| P11 | region/state.clj 2449-2467, `shock-sweep` consolidation.clj 428 | after a shock the rows it is about count less | **M9** | none |

### What is recalled

| | Where | What for | Then | Case |
|---|---|---|---|---|
| R1 | `retrieval-request` 1592-1608 | asks the episodes for the present state, its former names, and the goals | **branch**: the `:belief` in the request. The places of the goals: **M8** | G1 G2 H4 |
| R2 | `attach-working-context` 1635 (2169-2170), `contextual-action-model` | lays what is recalled over the table | **branch**: `hydrate-generative` and `hydrate-belief`, only for the belief that a plan starts from. The outcomes that are recalled: **M1** | H4 |
| R3 | `score-working-context` 1821 (2316-2321), `transition-hot-count` 1533, the second pass of the inference (hierarchy_runtime.clj 468-480) | how far recall is to be trusted | **M4** | H5 |
| R4 | `write-primitive-events!` 1542 (2361-2377) | keeps steps as episodes | **M5** | H4 |
| R5 | `:spatial-layout` 2152-2161, 2465-2468, `with-spacetime-frames` 1568 | each state has a cell on a sphere: to find episodes from near by, for the apical input (L2) and for the wings (K2) | **nothing**. The store takes a row without a cell (episodic.clj 65) | F1 |

### What to do

| | Where | What for | Then | Case |
|---|---|---|---|---|
| D1 | 747-750, `frame-outlook` 682, `outlook-candidate` efe.clj 362, `efe/select-action` in `decide` (decision.clj 386-389) | the expected free energy of each action, by the map as far as there is one | **branch**: `place-plan/rollout`. `decide` asks `efe` itself and wants an `:action-model`, so it has to take a plan that was made before | T5 C1 C3 |
| D2 | `joint-action-number` 1990 (2206), 688, `checked-proposal-entry` decision.clj 74 | the map knows signals, all others know actions by number | one border: `rollout` is asked for the action vectors of all numbers, and what it gives by signal goes on by number | H2 |
| D3 | `grounded-preferences` 497, 2254-2258, 2276-2278, the schema in `make-runtime` | which outcomes there are and which are wished for | **stays**. The outcome goes to P2 as well | none |
| D4 | `decision-efe-opts` hierarchy_runtime.clj 518-532, hierarchical_inference_control.clj 251-302 | what the inference gives the planner: a belief, a prior that has the goal, and the costs and durations that are recalled for the state | the belief: **there**. The goal: **M8**. Costs and durations are outcomes: **M1** | C2 C5 |
| D5 | `planner-of` efe.clj 404-407 | if actions take different times the plan leaves the map out | **branch**: `rollout` counts durations. To learn them: **M1** | C4 C5 |
| D6 | `habit-features` 690, `learn-habit` 766, 1375 | the habit goes by the place, the strongest need and the goals | the same with the name of the place: **M6** | F1 H3 |
| D7 | `:observation-key` 801 | how often something was seen, for curiosity | the same: **M6** | F1 |
| D8 | 615-625, 752-756, 807-816 | what the sequence memory, the arbiter and the skills propose | **stays** | none |
| D9 | 1316-1324, 821-825, 940, `learning-gain` hierarchy_runtime.clj 534 | which blocks are precise or surprising, and how much is learned at a time, by the inference | **M7** | none |

### What is kept

| | Where | What for | Then | Case |
|---|---|---|---|---|
| K1 | `realized-trajectory` 1337, `enqueue-realized-step` 1392, `close-last-step` 1412, `update-consolidation` 1498 (2405-2413) | steps wait for a quiet moment. Then the sequence memory replays them and the habit learns from them | the queue **stays** for the replay: `frames` has no active columns, action SDRs or apical bits. The habit: **in work**, `distill` from `frames/steps` | F1 H6 |
| K2 | `consolidate` 1485 (2437-2461), consolidation.clj 296-421 | tables of how often a state stays, how long wings last, and the prior of the inference | **nothing**. How long a step took is an outcome (**M1**) | T1 |
| K3 | `left?` 1433, `frame-changed?` 1439, `resume-frame` 1466, `consolidate-left` 1474 | what was learned in a frame is saved when that is left | which frames those are: **in work**, `frames-at`. The rest stays | H6 |

### Larger units

| | Where | What for | Then | Case |
|---|---|---|---|---|
| L1 | `make-coordinator` 1168, `prepare-episode` 2171-2176, `run-stage` 2386-2403, `pending-hierarchy-ctx` 468, `ended-option` 1326 | levels of basins, options and their durations, goals | **M8** | G1 G2 F1 |
| L2 | `efference-apical-input` hierarchy_runtime.clj 398-425 (2415, 1382, 618) | the goal, the place and what was recalled, as context of the sequence memory | the goal: **M8**. The place: section 6, number 4 | none |
| L3 | 1172-1175, `attach-inference` 2180, `finalize-inference` 2433-2434 | a belief over the numbered states, and other names for one look | **nothing** | none |
| L4 | `observation-packet` 2164-2165 | the cue bits of a look, for recall and the episodes | **stays**. It takes `:width` and `:max-observe-bits` from the inference (hierarchical_inference_observation.clj 61-70) and has to get them from the feature space | none |

### The agent as a whole

| | Where | What for | Then | Case |
|---|---|---|---|---|
| W1 | `snapshot`, `restore` 1235-1263 | a copy goes on as the original does | **there**: a state of `frames` is plain data, and to copy it after 170 moments took about 20 ms. `:thought` must not be kept in it. That it goes on alike needed **M11** | T1-T5 H8 |
| W2 | `freeze` 1265, `learned-slots` 1954, `learned-paths` 1959, `without-learning` 1965 (2559-2561) | an agent that learns nothing more, for every score in `bench.learning` | **M3** | T4 |
| W3 | `derive-telemetry` 910-957, `:states` in `bench.learning` 489 | what the agent knows and did, for telemetry and reports | the number of moments and of places, the last of `frames/steps`, and the plan's own telemetry, which has the shape it had | none |
| W4 | nothing keeps it small today but the slots | time and room | one budget (R5 of the plan), see section 6, number 1 | none |
| W5 | 1217-1220, `:frames?` in `bench.learning` 428 | who has which map | one option, see section 4 | none |

## 2. What is missing, and what it would have to give

**M1. Outcomes, and how long a step took** (P2, D4, D5, K2, R2; PG-1 step 5).
`observe-transition` throws on `:outcome`. It has to take `{modality value}` beside
`:shows` and `:agent`, and count it once by place and signal, and by guards as it
does with looks. `generative-step` has to tell with each hypothesis
`:outcome-dist {modality {value p}}` and `:parameter-novelty {modality nats}`, which
`rollout` reads already. A duration is such an outcome. `rollout` takes durations
from its options only, so it would have to read them there. No world of the benches
or of Doom tells one. And `hydrate-generative` tells which places, looks and links
are recalled, but not what came of the steps. Today that makes an action cost more
that failed or hurt then (`:risks`), and take as long as it did (`:durations`).

**M2. An ending** (P10; PG-1 step 5). After the last step there may be an outcome
and no look, and `observe-transition` throws if nothing is sensed. If a time limit
cut the episode off, the outcome counts and where the step led is not known. If the
world ended it, nothing follows. `rollout` takes a hypothesis without a `:place` for
a place that is not known and goes on from there, so the two have to be told apart.
`bench.learning`, `bench.cross-domain` and Doom show the last look. The scenarios of
`bench.hierarchical-inference` do not, nor do the worlds of T1 to T5.

**M3. Following without learning** (W2; `frames`). `models/observe` takes `learn?`.
`frames` would need the same: the guesses are weighed by what is sensed, the visit
goes on, and `place-belief`, `generative-step` and `place-ref` can be asked, but the
log, the looks, the frames and the time when all is gone through again stay as they
were. To let a copy learn for the length of an episode and throw it away, as
`walks/never-tried` does, is no way out: the agent would hold two tables that differ
(T4), and it would learn while it is measured.

**M4. How far recall is trusted** (R3; nobody). `hydrate-generative` takes its
`:trust` from `:blend-log-weights`, and on places nobody sets those. Once a step,
before it is learned, somebody has to compare how likely what came was by the belief
with what was recalled and by the one without. `:log-likelihood` is only the second
of them.

**M5. Who writes the episodes** (R4; nobody). The form is given by
`hydrate-generative`: level 0, `:state-id` the name of the place,
`:action-or-option` the signal as it was given, and in the `:payload` the `:moment`,
what was sensed `:before`, and `:shows` and `:agent`. `:first-attempt?` is whether
`frames/steps` has that signal at that place, with the look that it had then (M6).
`:surprise` is now the share of the look that the sequence memory did not foretell,
and can stay so.

**M6. What is kept by the name of a place** (D6, D7; nobody). A place gets another
name when it turns out to be one with a place that was met earlier. So the weights of
the habit, its traces, the update that waits, and the counts of the curiosity have to
be looked up by `place-ref`, or renamed when a name changes, and what was learned by
both names has to be put together. In the walks of H3 the good place is called
`[25 36]` when the agent finds it, and `[0 6]` in the end (second budget of section 6).

The name alone is not enough, though. If all places look different, or a way is short,
`frames` takes them for one place whose look is changed by what is done. That foretells
as well, but in the rooms of H1 the red hall and the closet behind it are both `[0 0]`.
What is good to do in one of them is not in the other. So whatever is kept by place has
to go by the place and by what it shows there.

**M7. What deserves attention** (D9; nobody). Precision and surprise of each block
come from the inference (`:last-attention`). By places the surprise of a sense is how
unlikely what came was by the `:features` of the answer, and its precision how sure
that answer was. Without the inference the learning gain is 1.

**M8. Goals out of view** (R1, D4, L1, L2; `place-plan`). `:kept` and `:focus` of
`rollout`, as in the design of the hierarchy, section 2. Recall needs the places that
`:focus` leads to. The runtime needs to break off a way and to go on with it later
(#104).

**M9. A shock** (P11; to be decided). The table forgets a part of what a shock is
about. `frames` learns how often things turn out different (`:doubts`), and nobody
tells it of a shock.

**M10. Which senses the sequence memory goes by** (S3; to be decided). `frames` tells
which senses are the agent's own, and not which one tells nothing at all. Without
that the columns of such a sense count again.

**M11. A copy that keeps the order** (W1; `holon.arrays`). Done on this branch.
`clone-value` made a plain map or set of a sorted one. Rulesets hold their `:rewrites`
and `:pending` sorted, as what follows from the shortest words is to be found first. If
not all had followed yet, a copy found other rules than the original with the same
budget: in 23 of 36 pairs of budgets for a grid with four signals. Now none does.

**M12. The way after a bad look** (S2; `frames`). If all is one place whose look is
changed by what is done (M6), a look that was never seen before leaves nothing to go
by. In the two worlds of H7, a ring of four rooms and one of three numbers, `frames`
foretells nothing after any of the bad looks that the case asks about, with each of the
three budgets of section 6. In a ring of eight rooms that can be gone both ways it was
right after the fourth bad look, and after all from the sixth on (one seed, second
budget). Today what was foretold stands in for what was seen badly, and the way is not
lost. So with step 2 the agent would get worse here, unless `frames` gets to go by where
the signal leads.

## 3. The cases

They are in `test/holon/sensorimotor/cutover_transitions.clj` (T),
`cutover_folding.clj` (F), `cutover_goals.clj` (G), `cutover_places.clj` (H) and
`test/holon/agent/cutover_planning.clj` (C). The suite runs none of them on this
branch. `feat/place-plan` asks C1 to C6 of `rollout`. H1 to H8 are met by an agent that
only counts, and each finds one that gets wrong what it is about. That is tested in
`cutover_places_test.clj`, which the suite runs.

| | Case | Rows | To ask it of places |
|---|---|---|---|
| T1 | `a-step-counts-once` | P1 P6 P8 K2 W1 | needs M2. `:transitions` and `:stays` from `frames/steps` of all moments, by the likeliest reading |
| T2 | `a-step-keeps-its-places-when-room-is-made` | P1 P5 P6 W1 | needs M2. There is no `:room` on places. It asks something again once moments are cut from the log (R5 of the plan) |
| T3 | `an-ending-is-learned` | P1 P2 P6 P10 W1 | needs M1 and M2 |
| T4 | `what-is-learned-is-kept-once` | P1 P8 P9 W1 W2 | needs M2 and M3. `:kept` finds the tables of the frames and must find no other |
| T5 | `it-acts-from-where-it-is` | P1 P4 D1 W1 | needs M2. The likeliest place of the belief that the plan was made from |
| T6 | `a-step-between-unseen-places-is-learned` | P1 P4 P5 | a step that is only told has to come with a look at both ends, as a visit of its own |
| F1 | `a-name-folded-away-is-used-nowhere` | S3 P5 P7 R5 D6 D7 K1 L1 | its first part wants names that were folded for want of room, and its second folds two from outside. Places do neither. In the third two places turn out to be one by themselves: two pieces are laid on each other, or a visit that is over is read anew. The fourth needs M10 |
| F2 | `what-was-expected-can-be-met-without-a-sense` | S2 S3 | `:without` needs M10, or a sense that the agent finds to be its own |
| G1 G2 | `a-goal-that-is-a-state-is-its-place`, `a-goal-that-is-a-basin-is-all-of-its-places` | R1 L1 | need M8. A basin is a frame |
| C1 | `an-action-costs-the-same-whenever-it-is-taken` | D1 | asked on the branch |
| C2 | `a-cost-known-only-for-now-is-charged-once` | D4 | asked on the branch |
| C3 | `without-a-future-only-the-step-itself-counts` | D1 | asked on the branch |
| C4 | `the-map-counts-however-long-actions-take` | D5 | asked on the branch |
| C5 | `a-duration-known-only-for-now-holds-for-now` | D4 D5 | asked on the branch |
| C6 | `as-many-outcomes-as-there-are-count` | P2 | asked on the branch, with outcomes that a table tells. Of `frames` itself it needs M1 |
| H1 | `what-is-right-is-done-at-each-place` | P7 | needs M1 and M3 |
| H2 | `what-is-planned-learned-and-done-is-one-action` | D2 | needs M1 and M3. `:planned` is what `rollout` finds best by itself |
| H3 | `a-habit-holds-when-its-place-is-called-otherwise` | D6 | needs M1 and M6 |
| H4 | `what-was-kept-at-a-place-is-recalled-there` | R1 R2 R4 | needs M1 and M5 |
| H5 | `what-misleads-is-trusted-less` | R3 | needs M4 and M5 |
| H6 | `each-step-is-gone-through-once` | K1 K3 | needs `distill` and `frames-at`. `:taken-in` is what `distill` was given |
| H7 | `a-bad-look-is-not-learned-as-seen` | S2 | can be asked now, with bad looks that are unlike any other. The first of its two parts holds, the second needs M12 |
| H8 | `restored-it-goes-on-as-it-was` | W1 | what it foretells can be asked now, and holds with the last two budgets of section 6. What it does by itself needs M1 and M3 |

What H1 to H8 and the new part of F1 say of the runtime as it is:

- H1, H2, H5, H6 and H8 hold.
- H3 fails. The habit goes by what the map calls a place. The map comes to call the good
  place otherwise, and what the habit learned there is not found any more. None of CA-01
  to CA-47 says so. CA-38 is about names that were folded, and here none was.
- H4 holds for two places that look the same. For the place that is called otherwise by
  then it fails for the reason of H3: when the agent comes back to it for the first
  time, nothing is recalled.
- H7 finds that who saw badly is as sure as who saw it well, as the map is given what was
  filled in (row S2). The agent finds its way after bad looks, which is the other part.
- F1: no name was folded, as nothing notes that both names are one place.

No case covers S1, P3, P11, D3, D8, D9, L2 to L4 and W3 to W5. What stays has tests of
its own. F1 only looks for old names in P7, R5, D6, D7, K1 and L1, and T4 only whether a
copy has the same tables. H8 does not tell whether a copy keeps the order of M11, as in
its worlds all has followed from the rules by then. `arrays_test` holds that.

## 4. The order

One option at construction says who owns the map: `:frames` in `:initial`, where
`:frame-tracker` is now, holding `frames/nothing` or what an agent knows already. An
agent with `:frames` has no `:action-model` in `:regions` or `:beliefs`, no
`:frame-tracker` and no `:context-split?`. Whoever gives both gets an error. So does
whoever gives `:episodic-store`, `:consolidation`, `:hierarchy` or
`:hierarchical-inference` before the step below that brings it. So no agent has two
owners, and none leaves out a part in silence.

Old and new are compared as two agents in the same worlds with the same seeds, never
within one. A test holds that `observe-transition` is called once for every step that
was taken, ordinary, seen later, cut off or last, and that `models/observe`,
`frame-plan/observe`, `belief/update-action-model`, `belief/action-model-update`,
`context-split/observe` and `relevance/observe` are not called at all.

| | What | Needs | Green afterwards |
|---|---|---|---|
| 1 | **Cut.** Three stages are taken out of `step*` as they are: *sense* (2093-2105, 2117-2161 and the last look 1920-1952), *realize* (2244-2381) and *save* (2405-2414, 2433-2561). Before that the tests that record stages and replay runs | nothing | all suites, with the same actions, random numbers, snapshots and telemetry |
| 2 | **Learn.** The option, with a second *sense*, *realize* and *save*: S1, S2, P1, P2, P4 to P10, L4, W1 to W3, W5. What to do is given from outside, by `:collaborators :decision` as in the cases. Without that it is an error until step 3 | M1 in `observe-transition`, M2, M3, M12 | the suites for the old path as they were. T1 to T4, T6, H7 and H8 for the new one, run by the suite. The guard in `cutover_test.clj` names the runtime as who runs on the new core |
| 3 | **Plan.** `rollout` in the decision, and habit and curiosity by the name of the place: D1 to D7 without goals out of view | M1 in `generative-step`, M6, `feat/place-plan`, `decide` with a plan that was made before | the same, T5, the third part of F1, H1, H2 and H3 |
| 4 | **Compare.** On seeds that nobody looked at before: `bench.learning` with the old map and with places, and `frame_cutover.clj` for the planner alone. What counts as good enough is written down first. `bench.learning` has no recall, consolidation or hierarchy, so this can come before them, and it is done again after each | W4: section 6, number 1 | nothing changes in the engine |
| 5 | **Recall.** R1 to R5 | M4, M5, `feat/place-recall` | the same, H4 and H5 |
| 6 | **Consolidate.** K1 to K3, P3 | `distill`, `frames-at` | the same, and H6 |
| 7 | **Larger units.** L1 to L3, D9, S3 | M7, M8, M10 | G1, G2, F2 and all of F1 |
| 8 | **Switch.** The benches and Doom are given `:frames`. Doom, `bench.cross-domain` and `bench.hierarchical-inference` have no map today, so there places are held against numbered states, and that comparison comes first | 4 to 7 | Doom's unit tests, the bench tests |
| 9 | **Remove.** The old three stages and the option, `:action-model` in the runtime, slots, `frame_plan`, hierarchy and inference. The cases lose their paths `runtime-now`, `tables-now` and `frames-now`. The guard's `moved` gets who is off | M9 decided (P11). `bench.capability`, `bench.perception`, `bench.inference-learning` and `bench.hierarchical-inference` use slots by themselves, so they are asked of places or go as well | all suites |

Steps 1 to 7 can go to the main line of the work at any time, as nobody has the option
who does not ask for it. Until step 9 the old path is kept alive by its tests.
`make-runtime` is called 140 times in `runtime_test.clj` and 70 times in 16 other test
files. In step 9 each of those tests is asked of places or goes with what it is about.
By the words in them, of the 132 in `runtime_test.clj` 47 are about the hierarchy, 38
about consolidation, and 25 each about recall and the inference, some about several.

What an agent knows is not taken over. Its numbers do not tell places. But the log of
its old map has looks and signals, and `observe-transition` can be given those.

`frame_tracker` and the seven files that only it uses are in none of these steps. No
production code uses them, so Task 12 can take them out before Task 10.

## 5. What of Task 7 the switch needs

**Needed: step 1 above.** The tests of Task 7, step 1, that record stages and replay
runs, and then three functions:

- of *perceive*, *sense*: from the features to where the agent takes itself to be. It is
  in two places now, in `step*` and in `observe-final-frame`. In `step*` the sequence
  memory and the scope stand in the middle of it (2106-2116). They read nothing of the
  map, so its first part can move down to the second.
- of *learn*, *realize*: from the answer of the environment to what was learned of the
  step and what waits. The habit learns after that, in a collaborator of its own.
- of *finalize*, *save*: what is consolidated, which parts of the state are put
  together, and which are put back if the agent learns nothing.

*Decide* is a collaborator already (`:decision`). Of that only 2189-2197 is in the way,
where the table that it gives back is written to `:regions` and `:beliefs`.

If these three are collaborators as `:decision` and `:learn` are, the option is three
other functions and another part of the initial state, and nothing in `step*` asks which
map there is.

**Only tidying.** `runtime_construction.clj` and taking `make-runtime` apart: the option
needs one line in it, 1217, and the check for two owners. Encoding, spatial pooler,
sequence memory, scope, the call of the environment and the telemetry as stages of their
own. That is less work after step 9, when about 490 lines of helpers and 180 of `step*`
are gone, a quarter of the file.

## 6. To be decided

1. **Time** (W4). What an agent of `bench.learning` lived in `:rooms` with seed 37 was
   given to `observe-transition`, 160 moments in 15 visits. All that this agent does in a
   step takes 52 ms.

   | Budget | 64 moments | 128 | 160 | the longest | what came was foretold with |
   |---|---|---|---|---|---|
   | none | 34 s | 182 s | 347 s | 128 s | -160.1 nats |
   | 16 guesses, 1 more way, 1 rule, 1 tie, no other readings | 6 s | 33 s | 88 s | 21 s | -148.5 nats |
   | 8 guesses, none of the others | 2 s | 7 s | 11 s | 3 s | -165.8 nats |

   It takes longest to go through all again, which is due whenever there is twice as much
   (`:next-fit`), and then to begin a visit. To go on within one takes 60 ms. A decision
   takes 0.12 s and took 0.02 s, by the runs on `feat/place-plan`. So the runtime has to hand
   on a budget. Here it foretold better with the first than without, and with the second a
   little worse. I would have it go through all again when the agent is quiet, as it
   consolidates then (K1), and `observe-transition` only tell that it is due. What it takes to
   begin a visit has to come down in the engine. This is one world and one seed, with other
   programs running beside it.
2. **A shock** (M9). I would give it nothing in its place: what came is evidence already,
   and `frames` learns how often things change. A world that changes at once has to show
   that before the old way goes.
3. **Names that the world tells** (P4). Today an agent that is told `:state-id` knows by
   that where it is. A name is no evidence for a place, so an agent that is told and not
   shown would have to get it as a sense. The benches that tell one show it as well.
4. **The place as context of the sequence memory** (L2). It gets bits for the cell of the
   state now. I would leave them out, as names of places change and bits do not.
5. **A sense that tells nothing** (M10). Either `frames` tells it, or the sequence memory
   goes without that.
