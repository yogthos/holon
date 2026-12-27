# A runtime on places: its design, and a map of what it takes the place of

By `fixplan.md` (4.8, Phase 2) `sensorimotor/runtime.clj` is not moved to the new
core. It stays as it is, as the old side of the comparison, and
`src/holon/sensorimotor/frame_runtime.clj` takes its place. Sections 1 to 4 are the
design of that. Section 5 tells where the runtime of today and what it calls read or
write the old world model, what for, and what does that afterwards.

**In short**

1. A step is: *decide*, *act*, *perceive*, *observe*, *record*. An episode begins with
   *perceive* and *observe*. What a step came to is told to the map in that same step, so
   nothing is open between two steps.
2. `observe` alone calls `frames/observe-transition`, once for each step and once where an
   episode begins, the last step as well, with a last look or without one.
3. The agent is one value of plain data. All functions are in a second one that never
   changes: `(step runtime state)` gives the next state.
4. Each block of each sensor is a sense of its own. A sensor without an input is left
   out. A bad look is told as it was sensed.
5. The plan's scores go to `inference_policy`, and nothing else does so far.
6. An ending must not count as nothing in the plan. Else the agent ends it all where that
   is the shortest way out (section 2).
7. Missing in the engine: following without learning (M3), a bad look and a missing sense
   (M12, M14). Six of the cases wait for that.

## 1. The design

### The five stages

Each is a function of the runtime and the state, and gives the state.

| Stage | What it does |
|---|---|
| `decide` | asks the map where the agent may be (`place-belief`), has `rollout` score all signals by the wishes that follow from the needs now, and gives those scores to `policy-posterior`. That draws one with the agent's own random numbers, or takes the best |
| `act` | gives the signal to the environment, and keeps what was done: the signal, what it brought as outcomes, and whether the world ended the episode |
| `perceive` | runs those sensors that have an input. It gives `{sense [bit ..]}`, a block being a sense, without those that only tell of a change (`:change?`). After an ending it takes the last look, if there is one |
| `observe` | tells the map what was done together with what was sensed, and takes it out of the state |
| `record` | writes down what the step was and what the map made of it. After an ending the sensors start anew, and the next step begins an episode |

`step` runs them in that order, after `perceive` and `observe` if an episode begins. That
is the pipeline of 4.8, but it starts with the decision. Today a step waits until the next
one looks. The next look is there as soon as the environment has answered, though. If it is
taken then, an agent that is copied, frozen or stopped between two steps has learned all
that it did, once.

### What the map is told

| What happened | What `observe-transition` gets |
|---|---|
| an episode begins | `:shows` and `:agent`, no signal |
| a step, and it goes on | `:signal`, `:shows`, `:agent`, and `:outcome` with `:over false` |
| the world ended the episode | the same with `:over true` |
| a time limit cut it off | the same with `:over false`, as the world did not end it |
| nothing was shown at the end | the same without `:shows` and `:agent` |
| a sensor had no input | the same without its senses. One that has an input and finds nothing is told as `[]` |

`:over` is told of each step. If it was only told where it is true, the map could not
learn that an episode ends there one time in ten.

Which senses are likely to be the agent's own (`:agent`) is an option. Whether they are the
map finds out.

### The state

| Key | What |
|---|---|
| `:map` | the state of `frames`: all that was learned, and where the agent may be |
| `:sensors` | `{id {:state .. :step n}}` |
| `:needs` | what the last look told of them |
| `:random`, `:steps`, `:episodes` | where the random numbers are, and how much there was |
| `:begins?` | the next look is the first one of an episode |
| `:decision`, `:done` | what was decided, and what was done and is not told yet. The second is empty between two steps |
| `:last` | the last step: signal, outcome, how it ended, which senses were missing, how likely what came was, what the map and the plan left out |
| `:env` | where the world is. It is the environment's, all else is the agent's |

The state of `frames` has no functions and no arrays, and neither has that of the sensors
for pictures and for sound. So the state is its own snapshot. It can be written as text
and read again, but for M13.

### What does not change

`make-runtime` takes these, and an error for any other, so that nobody hands it a store or
a hierarchy and never hears that it is not used:

- `:env`, `{:observe :step}` as the benches have it
- `:sensors`, `[{:id :adapter :opts} ..]` as `sensory/make-pipeline` takes them, and `:own`,
  the senses that are likely the agent's own
- `:signals`, all that can be given. A signal is what the map and the environment get, `[2]`
  or `[1 0]`. Its place in the list is its number, which only `inference_policy` sees
- `:outcomes`, a function of the needs before and of what the environment answered, that gives
  `{what number}`, and `:preferences`, `{what [nats ..]}` or a function of the needs
- `:budget` for the map, `:plan` for `rollout`, `:policy` for `policy-posterior`, and `:seed`

`grounding` is to be deleted, so the runtime does not call it. The benches can go on making
the two functions with its `encode-observation-outcome` and `preferences-from-needs`. Those
have to find another home before Phase 6.

It names `frames`, `place_plan`, `inference_policy` and `sensory`, and nothing that the guard
in `cutover_test.clj` lists. By `decision` and `efe_math` it still loads the old belief model,
without using it. To cut that is for Phase 6 as well.

### Where the rest goes in

| What | Where | As |
|---|---|---|
| votes (Phase 4) | after `observe` | `:map` becomes several, each told of the step by senses of its own. What they agree on is a belief to plan from. No map is told it |
| recall (Phase 5) | before the plan | `hydrate-belief` around the belief, `hydrate-generative` as the `:step` of `rollout`. Both only read |
| habit, skills (Phase 5) | in `decide` | proposals to `policy-posterior`, by number. Distilled in `record` |
| goals out of view (Phase 3) | in `decide` | `:kept` and `:focus` of `rollout` |
| episodes, going through all again (Phase 5) | in `record` | what `observe` told, with the moment it got. Going through it when an episode has ended |
| the sequence memory | beside `observe` | a proposal, and how surprising a look is. It never changes what the map is told |

## 2. What the engine still has to give

| | What | Where it stands | Who waits for it |
|---|---|---|---|
| M1 | outcomes in `observe-transition`, `:outcome-dist` in `generative-step` | built, gates next | T3 H1 H2 |
| M2 | a last step without a look, and an ending as an outcome | built, gates next | T1 T2 T4 T5 |
| M2 | an ending in `rollout` | missing, see below | an agent that would rather end it than wait |
| M3 | following without learning | missing, in none of the steps that are planned | T4 H1 H2 H8, and every score of an agent that is frozen |
| M12 | the way after a bad look | the next step of the engine but one | H7 |
| M14 | a sense that is missing | the same step | H9 |
| M13 | rules that were read from text go on as they were | missing, small | an agent that is stored |
| M15 | how much there is to learn from a step | missing | no case. Without it the agent tries what is new only by chance |

**M2, an ending in the plan.** It said here that nothing follows an ending. For the plan that
is wrong. Every step costs something, also one that brings what is wished for most. So if
nothing is counted afterwards it is cheapest to end it soon. Four steps from something good,
with a pit beside the way, the free energy of going on and of the pit are:

| What is counted after an ending | On | Into the pit |
|---|---|---|
| nothing | 4.36 | **2.41** |
| that nothing is known, as `rollout` does now if there is no place | **27.3** | 29.2 |
| what it brought, for ever, as `grounding/absorb-terminal` has it today | **11.0** | 48.2 |

(`:beta` 1, `:gamma` 0.95, wishes 0, 1 and -1 for nothing, something good and the pit. With
`:beta` 3 the same is chosen in each row.) So where `:over` is true `rollout` has to count
what came of the step once more for each step after it. If there was a last look it also must
not look for what is to be learned behind it.

**M3.** `observe-transition` would take that nothing is to be learned: the guesses are weighed
by what is sensed, the visit goes on, and `place-belief`, `generative-step` and `place-ref` can
be asked, but the log, the looks, the frames and the time when all is gone through again stay as
they were. To let a copy learn for an episode and throw it away is no way out, as it would learn
while it is measured.

**M12.** If all is one place whose look is changed by what is done, a look that was never seen
before leaves nothing to go by. In both worlds of H7 `frames` foretells nothing after any of the
bad looks, with 8 guesses, with 16, and without a budget.

**M14.** `observe-transition` takes a sense that it is not told of for one that found nothing.
In H9 it then holds a place for another one, or for none that it knows, and loses its way after
three or four of the eight steps in either world. The runtime makes no difference between one
sense and all of them, so a step may also come without any while the episode goes on.

**M13.** Rulesets hold their `:rewrites` and `:pending` sorted. A copy keeps that (M11), but text
does not. Where not all had followed from the rules yet, rules that were read from text went on
otherwise with the same budget: in 23 of 36 pairs of budgets for a grid with four signals.

**M15.** `rollout` reads `:transition-novelty` and `:parameter-novelty`. `generative-step` tells
neither at `b9391f4`.

**Later.** Not needed for the first version, but by those who come after it:

- M4, how far recall is trusted: once a step, before it is learned, somebody has to compare how
  likely what came was with what was recalled and without. `:log-likelihood` is only the second
- M5, who writes the episodes: `record`, in the form of `hydrate-generative`: level 0,
  `:state-id` the name of the place, `:action-or-option` the signal as given, and in the
  `:payload` the `:moment`, what was sensed `:before`, `:shows` and `:agent`
- M6, what is kept by the name of a place: a place gets another name when it turns out to be one
  that was met earlier, and one place can show several looks. In the rooms of H1 the red hall and
  the closet behind it are both `[0 0]`. So a habit has to go by the place and by what it shows
  there, and be looked up by `place-ref`
- M7, what deserves attention, M8, goals out of view (`:kept`, `:focus`), and M10, which senses
  the sequence memory goes by
- of M1, how long a step took: `rollout` takes that from its options only. No bench tells it

M9, a shock, is in section 6. M11, a copy that keeps the order, is done.

## 3. The cases

They are in `test/holon/sensorimotor/cutover_transitions.clj` (T),
`cutover_folding.clj` (F), `cutover_goals.clj` (G), `cutover_places.clj` (H) and
`test/holon/agent/cutover_planning.clj` (C). `feat/place-plan` asks C1 to C6 of `rollout`.
H1 to H9 are met by an agent that only counts, and each finds one that gets wrong what it
is about. That is tested in `cutover_places_test.clj`, which the suite runs.

The first version is asked T1 to T6, H1, H2, H7, H8 and H9, and the suite runs that. Those
that wait for the engine are in a list there with what they wait for, and the test fails
as soon as one of them holds, so that it gets off the list.

| | Case | Rows | To ask it of places |
|---|---|---|---|
| T1 | `a-step-counts-once` | P1 P6 P8 K2 W1 | **asked**. `:transitions` and `:stays` from `frames/steps` of all moments, by the likeliest reading |
| T2 | `a-step-keeps-its-places-when-room-is-made` | P1 P5 P6 W1 | **asked**, though there is no `:room` on places. It asks something again once moments are cut from the log (R5 of the plan) |
| T3 | `an-ending-is-learned` | P1 P2 P6 P10 W1 | **asked** |
| T4 | `what-is-learned-is-kept-once` | P1 P8 P9 W1 W2 | **asked**. What is frozen waits for M3. `:kept` finds the tables of the frames and must find no other |
| T5 | `it-acts-from-where-it-is` | P1 P4 D1 W1 | **asked**. The likeliest place of the belief that the plan was made from |
| T6 | `a-step-between-unseen-places-is-learned` | P1 P4 P5 | **asked**. A step that is only told has to come with a look at both ends, as a visit of its own |
| F1 | `a-name-folded-away-is-used-nowhere` | S3 P5 P7 R5 D6 D7 K1 L1 | its first part wants names that were folded for want of room, and its second folds two from outside. Places do neither. In the third two places turn out to be one by themselves: two pieces are laid on each other, or a visit that is over is read anew. The fourth needs M10 |
| F2 | `what-was-expected-can-be-met-without-a-sense` | S2 S3 | `:without` needs M10, or a sense that the agent finds to be its own |
| G1 G2 | `a-goal-that-is-a-state-is-its-place`, `a-goal-that-is-a-basin-is-all-of-its-places` | R1 L1 | need M8. A basin is a frame |
| C1 | `an-action-costs-the-same-whenever-it-is-taken` | D1 | asked on the branch |
| C2 | `a-cost-known-only-for-now-is-charged-once` | D4 | asked on the branch |
| C3 | `without-a-future-only-the-step-itself-counts` | D1 | asked on the branch |
| C4 | `the-map-counts-however-long-actions-take` | D5 | asked on the branch |
| C5 | `a-duration-known-only-for-now-holds-for-now` | D4 D5 | asked on the branch |
| C6 | `as-many-outcomes-as-there-are-count` | P2 | asked on the branch, with outcomes that a table tells |
| H1 | `what-is-right-is-done-at-each-place` | P7 | **asked**, waits for M3 |
| H2 | `what-is-planned-learned-and-done-is-one-action` | D2 | **asked** without `:habit`, waits for M3. `:planned` is what `rollout` finds best by itself |
| H3 | `a-habit-holds-when-its-place-is-called-otherwise` | D6 | with the habit, needs M6 |
| H4 | `what-was-kept-at-a-place-is-recalled-there` | R1 R2 R4 | with recall, needs M5 |
| H5 | `what-misleads-is-trusted-less` | R3 | with recall, needs M4 and M5 |
| H6 | `each-step-is-gone-through-once` | K1 K3 | with the habit, needs `distill` and `frames-at`. `:taken-in` is what `distill` was given |
| H7 | `a-bad-look-is-not-learned-as-seen` | S2 | **asked**, waits for M12. The first of its two parts holds |
| H8 | `restored-it-goes-on-as-it-was` | W1 | **asked**. What it foretells holds. What it does by itself waits for M3 |
| H9 | `what-is-missing-is-not-what-is-there` | S1 | **asked**, waits for M14. The runtime of today stops with an error if a sensor has no input |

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

No case covers P3, P11, D3, D8, D9, L2 to L4 and W3 to W5, and none asks what the plan
makes of an ending (section 2). F1 only looks for old names in P7, R5, D6, D7, K1 and L1,
and T4 only whether a copy has the same tables. H8 does not tell whether a copy keeps the order of M11, as in
its worlds all has followed from the rules by then. `arrays_test` holds that.

## 4. The order

| | What | Needs | Green afterwards |
|---|---|---|---|
| 1 | **The first version**, as in section 1. Nobody uses it, and no default changes | M1, M2, `feat/place-plan` | T1 to T3, T5, T6, and those parts of T4, H7 and H8 that wait for nothing |
| 2 | **The senses** in the engine, and to follow without learning | M3, M12, M14, an ending in the plan | all that the first version is asked |
| 3 | **Compare** (2.3). `bench.learning` with either runtime, on seeds that nobody looked at before, in the same worlds. What counts as good enough is written down first | step 2, M15, and the time (section 6, number 1) | nothing changes in the engine |
| 4 | **Votes**, then **recall**, **habit** and going through all again, each compared like that | Phases 3 to 5, M4 to M8 | H3 to H6, G1, G2, the third part of F1 |
| 5 | **Switch and remove** (Phase 6). The benches and Doom get the new runtime. `runtime.clj` goes with all that section 5 tells of, and the cases lose the paths that end in `-now` | M9 and M10 decided | all suites |

Old and new are compared as two agents in the same worlds with the same seeds, never within
one. What an agent knows is not taken over, as its numbers do not tell places. But the log of
its old map has looks and signals, and `observe-transition` can be given those, as
`dev/measure/real_log_told.clj` does.

In step 5 the tests of the old runtime are asked of the new one, or go with what they are
about. `make-runtime` is called 140 times in `runtime_test.clj` and 70 times in 16 other test
files. By the words in them, of the 132 tests in `runtime_test.clj` 47 are about the hierarchy,
38 about consolidation, and 25 each about recall and the inference, some about several.

## 5. What the runtime of today does with its world model

Read at `102013d`, with `feat/place-plan` at `ffa34d3` and `feat/place-recall` at `809c6c6`.
A number without a file is a line of `runtime.clj`. What the runtime calls `:frame-tracker` is
a state of `columns/models`. The namespace `frame_tracker` has nothing to do with the runtime.

*Then* says what does it afterwards:

- **nothing**: it goes, and nobody does it any more
- **there**: in `frames` or in the first version already
- **branch**: done on one of the two branches named above
- **in work**: `frames-at`, on a branch of that name by now, and `distill`
- **M1** to **M15**: missing, or missing then, see section 2
- **stays**: it is still needed, beside the map

*Case* names the cases of section 3 that are about it.

### What is sensed

| | Where | What for | Then | Case |
|---|---|---|---|---|
| S1 | `features/lasting` 2093, 1946-1948 | the look for the map: all senses in one vector, without what only tells of a change | **there**: `:shows {sense look}`, each block being a sense. Which senses tell of the agent itself is found out (`carried`). A sense that is left out counts as one by which nothing came, so one that was shut (`:focus-gate-fn`) can not be told from it: **M14** | H9 |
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
| P6 | a step still open: 2246-2258, 2282-2296, 2300-2315, 2515-2517, closed by `close-grounding-pending` 407 (2135-2142), dropped by `unseen-next?` 2271 | the step waits, by name and slot, until it is seen where it led | **nothing**. No step waits. That the world tells the next state is no other case | T1 T2 T3 |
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
| D1 | 747-750, `frame-outlook` 682, `outlook-candidate` efe.clj 362, `efe/select-action` in `decide` (decision.clj 386-389) | the expected free energy of each action, by the map as far as there is one | **branch**: `place-plan/rollout`, and its scores to `policy-posterior` | T5 C1 C3 |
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
| W5 | 1217-1220, `:frames?` in `bench.learning` 428 | who has which map | **nothing**. The new runtime is a file of its own | none |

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
   little worse. The plan has that nothing is gone through again in the end (1.5). Until then
   the first version is slow by just that. This is one world and one seed, with other programs
   running beside it.
2. **A shock** (M9). I would give it nothing in its place: what came is evidence already,
   and `frames` learns how often things change. A world that changes at once has to show
   that before the old way goes.
3. **Names that the world tells** (P4). Today an agent that is told `:state-id` knows by
   that where it is. A name is no evidence for a place, so the first version does not read it.
   An agent that is told and not shown would have to get it as a sense.
4. **The place as context of the sequence memory** (L2). It gets bits for the cell of the
   state now. I would leave them out, as names of places change and bits do not.
5. **A sense that tells nothing** (M10). Either `frames` tells it, or the sequence memory
   goes without that.
