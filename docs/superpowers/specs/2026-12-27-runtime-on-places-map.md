# A runtime on places: its design, and a map of what it takes the place of

By `fixplan.md` (4.8, Phase 2) `sensorimotor/runtime.clj` is not moved to the new
core. It stays as it is, as the old side of the comparison, and
`src/holon/sensorimotor/frame_runtime.clj` takes its place. Sections 1 to 4 are the
design of that, which was accepted on 2026-12-27, and its first version is built.
Section 5 tells where the runtime of today and what it calls read or write the old
world model, what for, and what does that afterwards. Section 6 has what was decided,
and what is still open.

**In short**

1. The agent has columns. Each has a patch of the senses, a pooler, a sequence memory and
   a map (`frames`) of its own. The first version runs with one, and nothing in it knows that.
2. A step is the pipeline of 4.8, cut before *decide*: *decide*, *act*, *perceive*,
   *encode-htm*, *observe-local*, *vote*, *record*. What it came to is told to the maps in that
   same step, so nothing is open between two steps.
3. `observe-local` alone calls `frames/observe-transition`: for each column once for each step,
   and once where an episode begins. That holds for a step that ends it, with a last look or
   without, and for one where a patch is covered.
4. The decision goes by what the vote makes of the columns' beliefs. The vote is a function that
   is handed in. What is agreed is told to no map.
5. The agent is plain data, but for the pooler and the sequence memory of each column. They
   belong to the state that `step` gave last, and no thought gets hold of them.
6. An ending must not count as nothing in the plan. Else the agent ends it all where that
   is the shortest way out (section 2).
7. The engine finds its way after a bad look by now (M12), so H7 holds, and T6 as well. H9 and H10 do not hold in all, and
   `waiting` in `frame_runtime_cases_test.clj` has the steps at which they go wrong.

## 1. The design

### A column

| Key | What | From |
|---|---|---|
| `:htm` | its pooler and its sequence memory, a handle | 1.0 |
| `:map` | a state of `frames`: all that was learned, and where the agent may be | the engine |

Which blocks of the sensors are its patch, and which of them are likely the agent's own, is an
option of the runtime. A block may be in several patches. One that is in none, or that has another
width there, is an error. Each block stays a sense of its own up to the map, as that weighs each by
itself (1.3) and finds out which tell of the agent.

### The stages

Each is a function of the runtime and the state, and gives the state.

| Stage | What it does |
|---|---|
| `decide` | has `rollout` score all signals by what is agreed and by the wishes that follow from the needs now, and gives those scores to `policy-posterior`. That draws one with the agent's own random numbers, or takes the best. It also tells where the attention goes, and until the planner tells that, it stays where it was |
| `act` | gives the signal to the environment, and keeps what was done: the signal, what it brought as outcomes, and whether the world ended the episode. Then each column is told the signal and what comes from above (`expect`) |
| `perceive` | runs the sensors: `{sense [bit ..]}`, a block being a sense, without those that only tell of a change (`:change?`). What is covered is not in it: a sensor without an input, and a block that says `:visible? false`. After an ending it takes the last look, if there is one |
| `encode-htm` | each column makes codes of what is there of its patch (`encode`) |
| `observe-local` | tells each map what was done together with the codes of its own senses, and takes what was done out of the state. Nothing that the sequence memory says and nothing that was agreed goes in |
| `vote` | asks each map where the agent may be, and the vote what of that is agreed |
| `record` | writes down what the step was and what the maps made of it, and whether another episode begins now |

`(step runtime state)` runs them in that order. In the plan a step begins with the look. But that is
there as soon as the environment has answered. If it is taken then, an agent that is copied, frozen
or stopped between two steps has learned all that it did, once.

Where an episode begins there is a look and no step before it. That is `(begin runtime state)`: the
sensors and the sequence memories begin anew, and `perceive` to `record` follow. `step` does it by
itself where it was not done. Who wants to know what the agent believed when it decided does it
before.

`:attention` is where the focus is, and it goes to the vote and to the sequence memories. The way
that `rollout` means with the signal it takes, its `:focus`, is kept as `:way`. Nothing goes by
that yet.

### What is agreed

    (vote {:heard {column {:belief [hypothesis ..] :sensed? b}} :links l :attention a :learn? b})
    => {:agreed {column [hypothesis ..]} :links l}

`:heard` is the `place-belief` of each map, and whether the column sensed anything in this step.
`:agreed` is again a belief for each column, in its own names (4.5). The weights in all of them
add up to one, so the vote also tells how much each column counts. `:links` is what the vote has
learned of how the columns go together. That is its own, and it is asked once for each real step.

All columns are in one world, so `rollout` gets what may be the case for all of them at once (P2-3).
Such a hypothesis has one of each column, and its place is `{column place}`, of those that know it.
All other names in it, of places, senses and readings, say whose they are, `[column name]`. Each
column goes on believing just what it did. What comes of a signal is asked of the `generative-step`
of each column that knows where it is, or of all if none does. What the signal brings comes once, by
the mean of these. With one column it comes to the very scores of its own belief, and means the same
way.

Which hypothesis of one goes with which of another is told by `:links`, if they are
`{#{[column place] [column place]} p}`, how likely the two are together. What is left goes by an
assumption: the likeliest go together, and of those that are as likely the names decide. That errs
to one side. It leaves about the least doubt there may be, so to find out where the agent is seems
worth too little and never too much. Two columns that each tell half leave 0.66 nats too few for five
rooms around a corner, and 0.80 for ten numbers by what is left if they are divided by 3 and by 4
(`two-that-each-tell-half-seem-to-know-more-than-they-do`). Phase 4 has that to beat. To take them for
independent errs to the other side, by 0.29 and 0.15 there, and counts what several columns know alike
once for each.

If no vote is handed in, each column goes on believing what it does, and counts as much as any
other. For one column that is its own belief. For several it is what is left once all links are
cut, and Phase 4 has that to compare with. It is no good way to decide, as nothing but the assumption tells
how the columns go together.

### Who owns the pooler and the sequence memory

1. The state that `step` gave last does. To step an older one is an error once more was learned.
   All else of it can still be read.
2. Only `begin`, `act`, `encode-htm` and `snapshot` touch a handle. The plan is given the maps and
   the vote what they believe, which are values.
3. `(snapshot runtime state)` is plain data, with `encode-sp` and `encode-tm` for the handles.
   `(restored runtime data)` is an agent with handles of its own that goes on bit for bit the same,
   and there can be any number of them.
4. A frozen agent is a restored one whose runtime says `:learn? false`.

A pooler and a memory of the size that `bench.learning` has (1024 columns of 8 cells) can do that
as they are. Stored after 200 steps and loaded, they gave the same in the next 200 and came to the
same bytes. What was asked in thought between the steps left no trace. To store them takes 97 ms
and 17 MB, to load them 67 ms, and a step 3 ms.

### What is wanted of a column (1.0)

| Function | What comes back |
|---|---|
| `(make {:senses {sense width} :signals [signal ..] :seed n})` | a column that has learned nothing |
| `(begin column)` | the column as an episode begins: it expects nothing, and knows what it did |
| `(encode column {sense [bit ..]} {:learn? b})` | `[column {:shows {sense code} :surprised {sense code} :context code}]` |
| `(expect column signal {:place code :agreed code :attention code :goals code} {:learn? b})` | the column, that now expects what comes of the signal. Any of what comes from above may be missing |
| `(snapshot column)`, `(restored data)` | plain data, and a column |
| `(cell->sdr map place)`, of `frames` | the code of a place, as `place-belief` calls it. The runtime makes `:place` and `:agreed` with it, of the likeliest place. Until `frames` has it, it is one of the functions that are handed in for the columns |

A code is a sorted vector of numbers, as it goes into the log of the map. `:shows` are the active
columns, numbered throughout the senses. `:surprised` are those of them that nothing foretold, and
`:context` are the winner cells. Neither is told to the map yet (M16).

What has to hold for the codes:

1. **Covered.** A sense that is left out gets no code, and its pooler is not stepped. If all are,
   nothing is learned, and the sequence begins anew. One that found nothing is `[]`, and so is its code.
2. **Each sense for itself.** What is sensed has a code, however little it is, and no other sense
   changes that. So each has a pooler of its own, where the plan has one for each patch. In one for
   two senses, with 2 bits beside 20, 10 of 40 columns change if only the small one does, and after
   1200 looks not even one (`sensory_regions_test` holds the same). And with a threshold of 2, as
   most worlds of the benches have it, one bit gives no code and can not be told from nothing.
3. **Steady.** What was met keeps its code, and what is nearly the same gets nearly the same, from
   the start.
4. **Not surprised** where nothing was expected: `:surprised` is missing after `begin` and after a
   step that was covered.
5. **Not told what to see.** `:shows` is the same whatever came from above.

And for the handles:

1. What a function gives takes the place of what it was given. Once more was learned the old one is
   an error in each of them, in `snapshot` as well. Today `encode-sp` and `encode-tm` store an old
   handle without a word. What they store is neither what it was nor what came of it, and once
   loaded it breaks some steps later.
2. With `:learn? false` nothing that was learned changes.

`test/holon/sensorimotor/column_cases.clj` asks all this of the functions of a column, whatever
makes the codes. The real column passes, and each case finds a damaged one that gets wrong what it is about.

*Steady* is asked of the column. The runtime does nothing for it: nothing learns before the map
does, and nothing waits. What a new pooler sees for the first time it learns at once, and leaves
alone afterwards. It is not so yet. With one bit in ten wrong, 27 of 40 columns stay in a new pooler, and 38 in
one that has seen 2000 such looks. In six walks of 60 steps, in rooms and in numbers, the map
foretold 3 to 24 nats worse by the codes of a new pooler than by what was sensed, and took up to two
looks for new that were not. By the codes of a skilled one it did as well as by what was sensed. If
nothing is wrong with the looks the codes hardly move: of 40 columns 34 to 40 are the same after
2000 steps.

### What a map is told

| What happened | What `observe-transition` gets |
|---|---|
| an episode begins | `:shows` and `:agent`, no signal |
| a step, and it goes on | `:signal`, `:shows`, `:agent`, and `:outcome` with `:over false` |
| the world ended the episode | the same with `:over true` |
| a time limit cut it off | the same with `:over false`, as the world did not end it |
| nothing was shown at the end | the same without `:shows` and `:agent` |
| a sense is covered | the same without it. One that finds nothing is told as `[]` |
| the whole patch is covered | the same without `:shows` and `:agent`, and the episode goes on. If it begins like that, only that it begins |

`:over` is told of each step. If it was only told where it is true, the map could not
learn that an episode ends there one time in ten. No other outcome can be called that.

Which senses are likely to be the agent's own (`:agent`) is an option. Whether they are the
map finds out.

### The state

| Key | What |
|---|---|
| `:columns` | `{id {:htm :map}}` |
| `:agreed`, `:links` | what the last vote came to, and what it has learned |
| `:attention` | where the focus is, nil until something tells it |
| `:sensors` | `{id {:state .. :step n}}` |
| `:needs` | what the last look told of them |
| `:random`, `:steps`, `:episodes` | where the random numbers are, and how much there was |
| `:begins?` | the next look is the first one of an episode |
| `:decision` | the signal that was taken and how likely each was, what the plan alone would have done, what it left out, and the `:way` that it meant |
| `:last` | the last step, or the first look of an episode: signal, outcome, how it ended, and for each column which senses were covered, its codes, how likely what came was, and what the map left out. While a step is under way that is `:now`, and between two steps there is none |
| `:env` | where the world is. It is the environment's, all else is the agent's |

The state of `frames` has no functions and no arrays, and neither has that of the sensors
for pictures and for sound. So all but `:htm` can be written as text and read again, but for M13.
What the `:way` asks for is looked up once somebody reads it, or by `snapshot`. For five steps that
took 50 to 65 ms where the plan itself took 90 to 340.

### What does not change

`make-runtime` takes these, and an error for any other, so that nobody hands it a store or
a hierarchy and never hears that it is not used:

- `:env`, `{:observe :step}` as the benches have it
- `:sensors`, `[{:id :adapter :opts} ..]` as `sensory/make-pipeline` takes them
- `:columns`, `{id {:senses {sense width} :own [sense ..]}}`, `:own` being the senses that are
  likely the agent's own. Only of a sense that is named here it can be told that it is missing
- `:htm`, the functions of a column, and `:vote`
- `:signals`, all that can be given. A signal is what the map and the environment get, `[2]`
  or `[1 0]`. Its place in the list is its number, which `inference_policy` and the environment see
- `:outcomes`, a function of the needs before and of what the environment answered, that gives
  `{what number}`, and `:preferences`, `{what [nats ..]}` or a function of the needs
- `:budget` for the maps, `:plan` for `rollout`, `:policy` for `policy-posterior`, `:learn?` and
  `:seed`. If no budget is given it is 16 guesses, 1 more way, 1 rule, 1 tie and no other readings,
  the best of the three in section 6

`grounding` is to be deleted, so the runtime does not call it. The benches can go on making
the two functions with its `encode-observation-outcome` and `preferences-from-needs`. Those
have to find another home before Phase 6.

It names `frames`, `place_plan`, `inference_policy`, `sensory` and the column, and nothing that the
guard in `cutover_test.clj` lists. By `decision` and `efe_math` it still loads the old belief model,
without using it. To cut that is for Phase 6 as well.

### Where the rest goes in

| What | Where | As |
|---|---|---|
| votes (Phase 4) | `:vote` | only that function. A column with a channel of its own is told what the signal is there, or none if it does not move |
| recall (Phase 5) | between `vote` and `decide` (*hydrate*) | `hydrate-belief` around what is agreed, `hydrate-generative` around the `generative-step` of each column. Both only read. The names in what is `:recalled` have to say whose they are, as all others do |
| habit, skills (Phase 5) | in `decide` | proposals to `policy-posterior`, by number. Distilled in `record` |
| goals out of view (Phase 3) | in `decide` and `act` | `:kept` and `:focus` of `rollout`, and `:goals` for the sequence memories |
| episodes, going through all again (Phase 5) | in `record` | what `observe-local` told, with the moment it got. The sequence memories go through it once an episode has ended |

## 2. What the engine still has to give

| | What | Where it stands | Who waits for it |
|---|---|---|---|
| M1 | outcomes in `observe-transition`, `:outcome-dist` in `generative-step` | there since `7c508c6` | T3 H1 H2, which hold |
| M2 | a last step without a look, and an ending as an outcome | there | T1 T2 T5, which hold, and T4 |
| M2 | an ending in `rollout` | there. The runtime always tells the plan that nothing follows what is `:over` | `it-does-not-go-on-in-thought-from-where-it-is-over`, which holds |
| M3 | following without learning | there | T4, which holds, and every score of an agent that is frozen |
| M12 | the way after a bad look | there (`feat/place-rules` 1f15176, b8a6e69) | H7 |
| M14 | a sense that is missing, or all of them | there, but what a missing sense was foretold to show gets lost where one place shows several looks in turn | H9 H10, which hold in the rooms but for one thing |
| M13 | rules that were read from text go on as they were | with who has `frame_rules` | an agent that is stored |
| M15 | how much there is to learn from a step | there | no case |
| M16 | what the sequence memory tells | missing | no case |
| 1.0 | the column, as section 1 wants it | there, and what the runtime takes if nothing else is given | no case |

A block can say that it is not `:visible?` by now, and `sensory` keeps that.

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
`:beta` 3 the same is chosen in each row.) So where the outcome is true that ends it all, what the
step brought counts for each later step as well, and nothing is to be learned behind it, also if
there was a last look. Which outcome that is, is an option of the plan, as the engine does not
know. The runtime hands it on with the others in `:plan`.

**M3.** With `:learn? false` in the budget `observe-transition` weighs the guesses by what is sensed
and goes on with the visit, and `place-belief`, `generative-step` and `place-ref` can be asked. Nothing is
learned from that. What was sensed within the visit counts as long as it lasts: a lid that the agent
opened is open, as that is where the agent is and not what it learned. With the first step of the
next visit all is as it was. To let a copy learn for an episode and throw it away is no way out, as it
would learn while it is measured.

T4 asks a frozen agent what it knows after each step of a visit that it began when it still learned.
So while the map only follows it has to tell what it has learned, and that is the state that the next
visit goes on from, its `:kept`. A visit that was not learned from its beginning is not learned to its
end either, also if learning is switched on again. The map does that by itself, but the pooler, the
sequence memory and the links of the vote would go on learning. So the runtime has to tell them not to
as long as a map has something `:kept`.

**M12.** If all is one place whose look is changed by what is done, a look that was never seen
before left nothing to go by. In both worlds of H7 `frames` foretold nothing after any of the
bad looks, with 8 guesses, with 16, and without a budget. Since `feat/place-rules` b8a6e69 it does.

**M14.** `observe-transition` takes a sense that it is not told of for one that found nothing.
In H9 it then holds a place for another one, or for none that it knows, and loses its way after
three or four of the eight steps in either world. If it is told of none it stops with an error
(H10). A last step may come without a look, if there is an outcome, and no signal is taken after it
until an episode begins. One that is not the last must be able to come without one as well, and an
episode may begin with one. Then there is neither a signal nor a look to tell.

**M13.** Rulesets hold their `:rewrites` and `:pending` sorted. A copy keeps that (M11), but text
does not. Where not all had followed from the rules yet, rules that were read from text went on
otherwise with the same budget: in 23 of 36 pairs of budgets for a grid with four signals.

**M16.** A surprise may bring a rule forward to be asked for, and the winner cells a place where the
agent may be. Neither tells how likely that is, as the way there is evidence already. And nothing may
be held back because no surprise came. They will come often: among nine places and among seven
numbers, where nothing ever changes, more than half of the columns burst in 40 of 100 steps after
400, and in 4 to 30 after 2000. The memory goes by the way there, and each new one surprises it.

**Later.** Not needed for the first version, but by those who come after it:

- M4, how far recall is trusted: once a step, before it is learned, somebody has to compare how
  likely what came was with what was recalled and without. `:log-likelihood` is only the second
- M5, who writes the episodes: `record`, in the form of `hydrate-generative`: level 0,
  `:state-id` the name of the place, `:action-or-option` the signal as given, and in the
  `:payload` the `:moment`, what was sensed `:before`, `:shows` and `:agent`. After a last step
  without a look `frames/steps` can not be asked, as it goes by a reading of the belief and there is
  none then. `place-ref` tells without one where a moment was
- M6, what is kept by the name of a place: a place gets another name when it turns out to be one
  that was met earlier, and one place can show several looks. In the rooms of H1 the red hall and
  the closet behind it are both `[0 0]`. So a habit has to go by the place and by what it shows
  there, and be looked up by `place-ref`
- M7, what deserves attention, and M8, goals out of view (`:kept`, `:focus`)
- of M1, how long a step took: `rollout` takes that from its options only. No bench tells it

M9, a shock, and M10, a sense that tells nothing, are in section 6. M11, a copy that keeps the order,
is done.

## 3. The cases

They are in `test/holon/sensorimotor/cutover_transitions.clj` (T),
`cutover_folding.clj` (F), `cutover_goals.clj` (G), `cutover_places.clj` (H) and
`test/holon/agent/cutover_planning.clj` (C). `feat/place-plan` asks C1 to C6 of `rollout`.
H1 to H10 are met by an agent that only counts, and each finds one that gets wrong what it
is about. That is tested in `cutover_places_test.clj`, which the suite runs.

The first version is asked T1 to T6, H1, H2 and H7 to H10 (`frame_runtime_cases_test.clj`), and the
suite runs that, with the real column. T1 to T6, H1, H2, H7 and H8 hold. H9 and H10 are in a list
there with all that is wrong. The test fails as soon as one of them holds, so that it gets off the
list, or if something else goes wrong.

One place can show several looks, one after the other, and the map often takes it so: a round of
six places is one place that looks otherwise after each step. So what these cases call a place is a
place together with what it shows.

Beside them the runtime has tests of its own:

1. Two columns: each map is told of its own patch alone, and of each step once.
2. What is agreed gets into no map. With a vote that turns all around the maps are the same, if
   the signals are.
3. To step a state twice is an error, and two agents from one snapshot go on the same.
4. No column is stepped by a decision or by a vote.
5. With one column `rollout` comes to the scores of its own belief, and with two that believe the
   same to those as well.
6. What comes of a signal is told by the column whose place it is, and by all where nothing is known.

| | Case | Rows | To ask it of places |
|---|---|---|---|
| T1 | `a-step-counts-once` | P1 P6 P8 K2 W1 | **asked**, and holds. `:transitions` and `:stays` by the signals in the log, and by where `place-ref` has each moment |
| T2 | `a-step-keeps-its-places-when-room-is-made` | P1 P5 P6 W1 | **asked**, and holds, though there is no `:room` on places. It asks something again once moments are cut from the log (R5 of the plan) |
| T3 | `an-ending-is-learned` | P1 P2 P6 P10 W1 | **asked**, and holds |
| T4 | `what-is-learned-is-kept-once` | P1 P8 P9 W1 W2 | **asked**, and holds. `:kept` looks for maps in all of the agent, and there must be one |
| T5 | `it-acts-from-where-it-is` | P1 P4 D1 W1 | **asked**, and holds. The likeliest place of the belief that the plan was made from, by what the map took the places for then |
| T6 | `a-step-between-unseen-places-is-learned` | P1 P4 P5 | **holds**. For a while a place that was come to once by each of two ways was taken for two, from `2dc6726` until the rules of places were repaired (P1-4). A step that is only told has to come with a look at both ends, as a visit of its own |
| F1 | `a-name-folded-away-is-used-nowhere` | S3 P5 P7 R5 D6 D7 K1 L1 | its first part wants names that were folded for want of room, and its second folds two from outside. Places do neither. In the third two places turn out to be one by themselves: two pieces are laid on each other, or a visit that is over is read anew. The fourth is about M10 |
| F2 | `what-was-expected-can-be-met-without-a-sense` | S2 S3 | is about M10. Or the sense is one that the agent finds to be its own |
| G1 G2 | `a-goal-that-is-a-state-is-its-place`, `a-goal-that-is-a-basin-is-all-of-its-places` | R1 L1 | need M8. A basin is a frame |
| C1 | `an-action-costs-the-same-whenever-it-is-taken` | D1 | asked on the branch |
| C2 | `a-cost-known-only-for-now-is-charged-once` | D4 | asked on the branch |
| C3 | `without-a-future-only-the-step-itself-counts` | D1 | asked on the branch |
| C4 | `the-map-counts-however-long-actions-take` | D5 | asked on the branch |
| C5 | `a-duration-known-only-for-now-holds-for-now` | D4 D5 | asked on the branch |
| C6 | `as-many-outcomes-as-there-are-count` | P2 | asked on the branch, with outcomes that a table tells |
| H1 | `what-is-right-is-done-at-each-place` | P7 | **asked**, and holds, also while the agent that is frozen learns on |
| H2 | `what-is-planned-learned-and-done-is-one-action` | D2 | **asked** without `:habit`, and holds. `:planned` is what `rollout` finds best by itself |
| H3 | `a-habit-holds-when-its-place-is-called-otherwise` | D6 | with the habit, needs M6 |
| H4 | `what-was-kept-at-a-place-is-recalled-there` | R1 R2 R4 | with recall, needs M5 |
| H5 | `what-misleads-is-trusted-less` | R3 | with recall, needs M4 and M5 |
| H6 | `each-step-is-gone-through-once` | K1 K3 | with the habit, needs `distill` and `frames-at`. `:taken-in` is what `distill` was given |
| H7 | `a-bad-look-is-not-learned-as-seen` | S2 | **asked**, holds |
| H8 | `restored-it-goes-on-as-it-was` | W1 | **asked**, and holds. With the column of 1.0 it asks that of its pooler and its memory as well |
| H9 | `what-is-missing-is-not-what-is-there` | S1 | **asked**. It holds in the rooms, and in the algebra but for step 50. The runtime of today stops with an error if a sensor has no input |
| H10 | `what-is-covered-is-only-gone-past` | S1 | **asked**. Each step holds in the rooms, and in the algebra but for step 26, the second of two in the dark. What it knows at the end is less than if it had seen all |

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
| 1 | **The first version**, as in section 1. Nobody uses it, and no default changes. In its tests a stand-in took the place of the column until 1b | M1, M2, `feat/place-plan` | T1 to T3, T5, T6, H1, H2, H8, and those parts of T4 and H7 that wait for nothing |
| 1b | **The column** took the place of the stand-in. The cases that held and those that did not were the same with either | 1.0 | the same |
| 2 | **The senses** in the engine, and to follow without learning | M3, M12, M14, an ending in the plan | all that the first version is asked |
| 3 | **Compare** (2.3). `bench.learning` with either runtime, on seeds that nobody looked at before, in the same worlds. What counts as good enough is written down first | step 2, and the time (the end of section 6) | nothing changes in the engine |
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
- **M1** to **M16**: missing, or missing then, see section 2
- **stays**: it is still needed, beside the map

*Case* names the cases of section 3 that are about it.

### What is sensed

| | Where | What for | Then | Case |
|---|---|---|---|---|
| S1 | `features/lasting` 2093, 1946-1948 | the look for the map: all senses in one vector, without what only tells of a change | **there**: `:shows {sense look}`, each block being a sense, and what is sensed of it the code of its column (1.0). Which senses tell of the agent itself is found out (`carried`). A sense that is left out counts as one by which nothing came, so one that was shut (`:focus-gate-fn`) can not be told from it: **M14** | H9 H10 |
| S2 | `fill-in-sensation` 1728 (2086-2092), `fill-in/finish` 2531-2535 | what the sequence memory foretold stands in for a bad look, for all that comes after it, the map as well | **nothing**. Nobody saw what was filled in, so the column and the map get what was sensed. The map has to weigh a bad look by itself: **M12** | F2 H7 |
| S3 | `relevant-columns` 1711 (2084), `relevant-features` 1719, `cell-counts?` 1676, `learn-relevance` 1795 (2555-2558), `fold-states` 1760 | finds out which senses matter, and folds states that differ in others only | **nothing** for places. The sequence memory goes by all codes of its column: **M10** | F1 F2 |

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
| D8 | 615-625, 752-756, 807-816 | what the sequence memory, the arbiter and the skills propose | **nothing** at first. Later as proposals to `policy-posterior` | none |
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
| L2 | `efference-apical-input` hierarchy_runtime.clj 398-425 (2415, 1382, 618) | the goal, the place and what was recalled, as context of the sequence memory | the place, what is agreed and the attention: `expect`. The goal: **M8**. What was recalled: **nothing** | none |
| L3 | 1172-1175, `attach-inference` 2180, `finalize-inference` 2433-2434 | a belief over the numbered states, and other names for one look | **nothing** | none |
| L4 | `observation-packet` 2164-2165 | the cue bits of a look, for recall and the episodes | **stays**. It takes `:width` and `:max-observe-bits` from the inference (hierarchical_inference_observation.clj 61-70) and has to get them from the feature space | none |

### The agent as a whole

| | Where | What for | Then | Case |
|---|---|---|---|---|
| W1 | `snapshot`, `restore` 1235-1263 | a copy goes on as the original does | **there**: a state of `frames` is plain data, and to copy it after 170 moments took about 20 ms. `:thought` must not be kept in it. That it goes on alike needed **M11**. The pooler and the sequence memory: `snapshot` of the column (1.0) | T1-T5 H8 |
| W2 | `freeze` 1265, `learned-slots` 1954, `learned-paths` 1959, `without-learning` 1965 (2559-2561) | an agent that learns nothing more, for every score in `bench.learning` | **M3** | T4 |
| W3 | `derive-telemetry` 910-957, `:states` in `bench.learning` 489 | what the agent knows and did, for telemetry and reports | the number of moments and of places, the last of `frames/steps`, and the plan's own telemetry, which has the shape it had | none |
| W4 | nothing keeps it small today but the slots | time and room | one budget (R5 of the plan), see the end of section 6 | none |
| W5 | 1217-1220, `:frames?` in `bench.learning` 428 | who has which map | **nothing**. The new runtime is a file of its own | none |

## 6. What was decided, and what is open

Decided on 2026-12-27:

1. **One pooler for each sense.** The plan forbids to flatten across modalities, and a block is what
   it means by a patch there.
2. **A column is steady from the start.** That is a requirement on it, and not on the runtime.
3. **Following without learning** (M3) comes in the engine together with M12 and M14, as section 2
   has it.
4. **An ending counts in the plan** as section 2 has it, by an outcome that is told as an option.
5. **The code of a place** (`cell->sdr`) goes by its stable id alone, not by coordinates. With those
   it would change as soon as a frame gets a grid, and what was learned by the old one would be lost.
6. **A shock** (M9) gets nothing in its place. What came is evidence already, and `frames` learns how
   often things change. A world that changes at once has to show that before the old way goes.
7. **A name that the world tells** (P4) is not read, as it is no evidence for a place. An agent that
   is told and not shown would have to get it as a sense.

Open:

1. **A sense that tells nothing** (M10), until the columns run. Today the agent finds that out for
   the sequence memory, and the plan removes it (`relevance`). F2 and the last part of F1 ask for it.
   Either `frames` tells it, or they are dropped with what they ask.
2. **Time** (W4). What an agent of `bench.learning` lived in `:rooms` with seed 37 was given to
   `observe-transition`, 160 moments in 15 visits. All that this agent does in a step takes 52 ms.

   | Budget | 64 moments | 128 | 160 | the longest | what came was foretold with |
   |---|---|---|---|---|---|
   | none | 34 s | 182 s | 347 s | 128 s | -160.1 nats |
   | 16 guesses, 1 more way, 1 rule, 1 tie, no other readings | 6 s | 33 s | 88 s | 21 s | -148.5 nats |
   | 8 guesses, none of the others | 2 s | 7 s | 11 s | 3 s | -165.8 nats |

   It takes longest to go through all again, which is due whenever there is twice as much
   (`:next-fit`), and then to begin a visit. To go on within one takes 60 ms. A decision
   takes 0.12 s and took 0.02 s, by the runs on `feat/place-plan`. So the runtime hands on a
   budget. Here it foretold better with the second row than without one, and with the third a
   little worse, and the second is what it takes if none is given. The plan has that nothing is
   gone through again in the end (1.5). Until then the first version is slow by just that. This is
   one world and one seed, with other programs running beside it.
