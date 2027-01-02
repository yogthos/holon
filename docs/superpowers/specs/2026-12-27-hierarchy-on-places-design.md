# The hierarchy on places (PG-2, step 5): design

**Proposal.** There is no second level with tables of its own, and no new kind of thing. `frames` already tells which frames the agent is in. The planner keeps the answers that `generative-step` gave it, and takes from them what lies beyond its view. Every moment is filed once.

Probed on `feat/place-rules` a588c76 and `feat/place-plan` d44bd3b, and for today's code on a trial merge of the open fix branches.

What it has to keep to:

- **C1** Frames may overlap or lie in each other. Only what the evidence speaks against excludes another.
- **C2** The whole belief is handed on: weights, readings, overlays and what is not known.
- **C3** Which places and signals correspond is handed on, with the moments that say so.
- **C4** What is recalled, voted or imagined is never counted as seen.
- **C5** Names stay good when more is learned.
- **C6** All functions are pure and work on a state of their own. There is no shared registry.

## 1. What becomes what

| Today | On places | Rooms / algebra | How it keeps C1, C2, C5 |
|-----|--------------|-----|-----------|
| **Level-0 state**, a number | The whole belief: every hypothesis with weight, reading, features, overlay and what is recalled, and the one without a place (`place-belief`, `generative-step`). | a tile / a number in a mode | C1: only readings of the way here exclude each other. C2: handed on whole. C5: a place is called by its first moment (`place-ref`), not by its look. |
| **Basin**, a cluster of states | A frame the agent is recognized in. `frames-at` (new) tells all of them for a hypothesis: the one its place is filed in, and each that lies over it. | hall, table, tray / term, part, factor | C1: each has a likelihood of its own; the frame in a place's name is only where it is filed. C2: a view beside the belief. C5: called by its first moment. |
| **Coupling count** | Nothing is counted. How frames lie on each other follows from what both show: pairs of places and of signals, with the moments that say so (`frames-at`). | one tile of table and hall / one factor of part and term | C1: any number of frames. C2, C3: all pairs are handed on. C5: pairs of names. |
| **Option**, a stored policy with a learned duration | The way that the values lead until it leaves the view or a guard asks for something (`:focus` of `rollout`). Not stored: every step is planned anew, so it ends by itself when the belief or a guarded feature changes. It takes as long as its steps do, by how often they fail. | get the key, then the door / set the mode, then rewrite | C1: it goes over places, whatever lies there. C2: every step is scored on the whole belief. C5: `:focus` tells the way by names (section 7). |
| **Goal**, a weighted prior over basins | What is still to come where the view ends, for each situation there, by the answers kept (`:kept` of `rollout`). No weight to set. | the next room / the next line | C1: as for options. C2: each hypothesis has its own value, a belief the weighted mean. C5: kept by names. |
| **Consolidated transition** | A moment of the log, filed once by `observe-transition`. `settle` asks again where moments belong and adds none. What is recalled, voted or imagined is no moment, so it can not be filed (C4). | a step / a rewrite | C1: filed in one frame, the rest is derived, so nothing counts twice. C2: the log stays raw, but see decision 3. C5: `place-ref` finds old names again. |

## 2. Interface

```clojure
;; frames is the only owner of what was learned
(observe-transition state transition budget)                          ; writes, as now
(settle state budget)                                                 ; writes, now private: ended, again
(place-ref state name) (place-belief state) (generative-step state belief signal budget)     ; pure, as now
(feature-rules state name) (guarded-links state name)                                        ; pure, as now
(frames-at state hypothesis) ; pure, new: [{:frame :place :likely :places {here there} :signals {here there} :provenance} ..]
(place-plan/rollout state belief signals {.. :kept kept})             ; pure, also gives the new :kept and :focus
(working-context/hydrate-generative state recalled)                   ; pure, as in the spec
(consolidation/distill habit state moments)                           ; writes the habit only, each moment once, from `frames/steps`
```

`:kept` is a cache, `{[place own shown asked] {signal answer}}`: which senses are the agent's `own`, what is `shown` there, and what the guards of that place ask of the agent. Anything else that has changed is carried on to the next place. It holds no counts, and the caller may drop it at any time. What is in view is always asked anew. Beyond it an answer is as old as the moment noted with it, and questions left over go to the oldest. Answers that rest on something recalled are not kept (C4). Names and `:kept` belong to one state of `frames`, there is no registry (C6).

Reading it off `guarded-links` and `feature-rules` is not enough. Where a signal was never tried, they tell neither that nor where the grid would lead, so the goal looked better out of view than in view and the agent turned back in front of it. Of six ways on learned maps 3 arrived like that, 5 with `generative-step` asked once for each place, and 6 with the answers also renewed on the way.

## 3. Files

- **Go after the cutover**, about 8,600 lines and their tests: `hierarchy*` except a small bridge in `hierarchy_runtime`, `hierarchical_inference*`, `metastable*`, `semimarkov*`, `state_discovery`, `context_split`. `inference*` and `emission` stay only while benches want them.
- **Change:** `place_plan` (`:kept`, `:focus`; the hook in the sweep is about six lines), `frames` (`frames-at`, `settle`; `parts` must stop dividing, see test 1), `working_context`, `consolidation` (keeps its queue for HTM replay and the habit; loses stay and outcome priors, durations, wing statistics), `grounding` (names only), `runtime`, `spacetime`, `efe_extensions`.
- **Stay:** `habitual`, arbiter and skills, `inference_policy`, `efe_math`, temporal memory, spatial pooler.

## 4. Acceptance tests

| Test | Rooms / algebra | What today's code does |
|---------|-------|-------------|
| 1. All frames that lie at a place are told, each for itself | a handle on a door in a wall, a tray half on a table / a factor in a part of a term | Refuses a place in two basins. `parts` on `feat/place-rules` fails too: it divides among frames that share places, so the handle (odds 3,200 to 1) and the tray (4 million to 1) are not told. |
| 2. What is recognized does not depend on how time was spent | two rooms / numbers and exponents; wandering, waiting, errands | Divides as the frames do in 2 of 8 / 0 of 8 random walks of 1200 steps, and never after waiting or errands. `frames`: 24 of 24 walks of 300 steps in four worlds (but see decision 2). |
| 3. Names hold when more is learned or the look changes | the same worlds | Of the names kept on dividing again 42 to 63 % mean other places. `frames`: 1 of 145 / 0 of 144 changed. |
| 4. The goal is out of view, questions per decision are fixed | three rooms / three lines, learned | On 12 places in a row, looking 2 steps ahead: 0 % arrive with the goal, 15 % without it, 40 % at random. |
| 5. What a guard asks for is out of view | key / mode | Options have no conditions (read, not probed). |
| 6. With a belief split over two places the value is the mean | two rooms / two lines | The goal's term is the same whatever is believed. |
| 7. An option lasts as long as the way | 2 steps / 5 steps | Says 4 to 10 / 1.8 to 6.6 after wandering or waiting. |
| 8. A step is counted once; plan, recall, replay and `settle` add nothing | a step / a rewrite | One step raises seven tables of where it leads and when. |
| 9. Two states of `frames` fed in turns end as each does alone; without `:kept` nothing learned differs | other senses / other signals | Shares only caches (read, not probed). |

## 5. The top-down goal

**As a weighted prior it should go.** It ignores the belief (test 6), and where a far goal is needed it does harm (test 4). My sweep could hardly show a benefit: its worlds have 4 and 6 places, and without a goal the agent gets there just as well.

**On places this changes, but only where the map is larger than the view.** Ways that arrived, rooms / algebra:

| | flat | with `:kept` | control: values of other places | flat, more situations |
|---------|----|--------|------|-------|
| Learned maps, 27 places, 6 situations a decision | 1 / 1 of 12 | 12 / 12 of 12, 1.08 / 1.00 times the shortest way | 1 / 0 of 12 | 48: 12 / 12 of 12, seven times the questions |
| Given maps, 279 places, 16 situations | 0 / 0 of 5 | 5 / 5 of 5, 1.00 times | 0 / 0 of 5 | 64: 0 / 0 of 5 |
| Given maps, 135 places, key / mode out of view, 16 situations | no / no | yes / yes, the shortest way (42 / 71 steps) | no / no | 64: no / no |

Learned means after 500 random steps, with 21 to 27 places seen. `:kept` was filled beforehand, at 279 places straight from the map. Starting empty, 11 / 11 of 12 arrive on the learned maps, mostly by longer ways. On given maps of up to 27 places flat and `:kept` are equal.

**Measuring it honestly:** equal numbers of `generative-step` calls, filling included, and time told; the arms above; learned maps of half, twice and eight times the view (64 situations by default); a locked way; both domains; new seeds, compared in pairs. Decided beforehand: if it gains nothing at a size that real runs reach, `:kept` goes as well.

## 6. What was decided

1. A recognized frame is enough as a basin. The option is the way planned now, and is not kept in what is known of the world. Skills may be learned on the side of the policy (section 7).
2. Three rooms joined corner to corner may stay one frame. A test pins that the same evidence divides them once one is met elsewhere.
3. **Changed.** Filing a visit by its best reading alone may strengthen that reading by itself. It is allowed as a shortcut only if the result is told as incomplete where something is still open. A full mode files all readings by their weight, and later evidence has to be able to bring the other one back. To be settled before the cutover.
4. An answer that is kept may be old, and makes the plan incomplete then. It is kept by the version of the rules, full place references, what the place, the agent and the places asked for show, horizon and options. Nothing recalled is kept.
5. Durations are outcomes, `:outcome {:duration n}`, counted by place and signal, and may differ from time to time. Nothing else owns them.
6. `observe-transition` counts outcomes, once, and only of what came.
7. When `settle` runs and what it may cost is part of the one budget (R5).
8. **Changed.** Names of frames and of the focus are features, and no interrupts are stored. But the runtime has to be able to break off a way when needs, preferences, focus or evidence change, and to go on with it later (#104). `:log-likelihood` alone is no learning gain, it is what a calibrated gain is made from.
9. The benches that only use what goes may go with it, once nothing else needs it.

`:kept` is a cache and not the goal. Goals, preferences and focus stay with the runtime, and a goal whose value is not kept is unknown, not replaced by one that is. Frames that share a place (Fix 3) come before this step.

## 7. What skills will need (#171)

Skills and habits that carry over to other frames are required. They come after this step, but what they are made from has to be there by then, so that nothing has to be filed or traced anew.

| What a skill is learned from | Where it is | Still missing |
|---|---|---|
| The steps, by reading | `frames/steps`: moment, both places as `[frame cell]`, what was shown | nothing |
| What an action is called here and what the agent did | `frames/steps`: `:signal` and `:given` | nothing |
| What it took: structure, the agent, places elsewhere | `feature-rules` and `guarded-links` by reading, `:guard` with full references | nothing |
| How signals and places correspond where frames lie on each other | `:signals` and `:places` of `frames-at`, with the moments that say so | `frames-at` |
| Where it was going | `:focus` of `rollout` as a way: `[{:place :signal :guard} ..]`, what ended it, and the goal it was for. A name alone is not enough. | `:focus` |
| What came of it and how long it took | `:outcome` of `observe-transition`, told by `steps` as well | PG-1 step 5 |
| Moments that were cut from the log | their summary keeps places, both names, guards and outcomes, or tells `:unknown` | R5 |

- **Two levels.** `consolidation/distill` reads the steps above. Today's weights over `:phi` and action numbers stay as what is learned locally on top. They are never all that is left of a way.
- **Priors only.** What is recalled or brought from elsewhere never goes through `observe-transition` and raises no count. An action that can not be matched for certain is `:unknown` and is explored.
- **Put together by outcomes.** Skills are combined by focus, guards and outcomes and judged by expected free energy, never by averaging how likely each makes an action.
- **What stays when the old hierarchy goes:** `habitual`, `skill`, `arbiter`, `inference_policy`, `decision_fusion` and what they need. `consolidation` gives up durations and outcome priors only once PG-1 step 5 counts them.

Tests to add in this step: a trace of `steps` and `:focus` is enough to find the same way in a second frame with other names (rooms and algebra), and planning, recalling and replaying it leaves all counts as they were.

**Not shown yet:** guards read from `frames` for the key of `:kept` (the probe was given them), what `frames-at` costs, noisy looks, several strong hypotheses at once. The samples are small: two walks per domain, five ways per given map.
