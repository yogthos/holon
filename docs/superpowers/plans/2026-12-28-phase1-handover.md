# Handover, 28 December 2026: Stage 0 / Phase 1 of fixplan.md

Phase 1 is not finished and its gate is not reached. The order of work is `fixplan.md` (owner's file, do not
edit). At the end of the phase: send `PHASE GATE REACHED — Stage 0/Phase 1` on the bus, then stop for the owner.

## Branches (all pushed unless said otherwise)

| Branch | Head | State |
|---|---|---|
| `feat/unified` | `abc088b` | one-mechanic + place-rules + dependency-baseline + P0 and P1 repairs. Not yet brought up to the branches below |
| `feat/ordered-rules` | `273e208` | OR-1 to OR-5, merged into the next one |
| `feat/frame-split` | `e3c3e51` | `frames.clj` split into frame_memory, _inference, _filing, _generative, _api, with ordered rules |
| `feat/soft-senses` | `e5cc9d4` | the above + what the agent has goes on while a sense is missing (closes H9, H10). `by_senses_test` on it is red on purpose: written before the code |
| `wip/factored-senses` | this branch | first version of factored place senses. NOT ready, see below |
| `feat/frame-runtime` | `f2249b8` | planner and runtime, P2-1 to P2-4. Old planner, 3 red checks in place-plan-test |
| `wip/planner-situations` | `cc21cfa` | new planner table, 2 red checks, see below |
| `fix/usual-by-look` | `30a375d` | what is usual of a signal where a rule holds with some looks only. guarded-test green, not merged, see below |

## Where fixplan stands

- Stage 0: P0-1..5, P1-1..4, OR-1..5, P2-5 done. P2-3 stays partly open until Phase 4. P2-6 (speed) waits for 1C.
- Phase 1B: 3 (opaque cell ids) and 4 (split) done. 1: own senses done, place senses in progress, soft readings not begun.
  2 (redundancy, five controls): only what `by_senses_test` asks. 5 is optional, not begun.
- Phase 1C: not begun.

## Factored place senses (`wip/factored-senses`)

Design: `docs/superpowers/specs/2026-12-28-factored-senses-design.md`, accepted by the architect (#241).
A look of a place told by several senses is `{sense look}` of all that told something. Raw rows are kept; they are
taken apart when priced (`place-rules/in-parts`): one part for whether the agent stayed, one for each sense, which may go
by the place or by a sense before it in order (`:goes-by`, learned in `going-by`, tables `[::by sense other look]` in `:usual`).
A sense that tells again after a gap is priced as telling for the first time.

Measured on two walks of 75 steps, old and new: surprise in rooms 80.7 and 89.3, in algebra 81.3 and 85.7; sure of the right place
.98 and .94, .99 and .81; same map; 14 to 50 s and 21 to 72 s. With one sense the chains world gives the same numbers as before.

`by_senses_test`, checks passed and failed. The draft is worse than the old code in two of the three that ran on both:

| Test | Old code | Draft |
|---|---|---|
| who is told the same again knows no more | 9 / 3 | 3 / 9 |
| what goes by chance tells nothing of the place | 7 / 1 | 1 / 7 |
| a sense that is gone for good | 3 / 3, 1 error | 7 / 5 |
| all that may be told adds up to one | no result | stopped early, 4 failures by then |

(The third is better in what passes, but not green.)

Known to be wrong:
1. The sums are not one. Look here first, as a wrong sum spoils all else.
2. A sense that goes by chance makes new places in rooms: 10 frames instead of 2.
3. One copied sense makes a wrong frame in rooms (`[2 7 9]`).
4. covered-test had 38 failures and place-rules-test 1 when they were stopped. Some may be calls of functions whose arguments changed.
5. Whole-state hashes of `split/parity` differ, more in algebra than the dropped `:parts` key explains. Not looked into.
6. Speed: 3.5 times slower.
Not run on it: missing-own-test (stopped), rules-by-look-test, the engine list.

Next: the sums, then why a chance sense splits places (compare step by step with the old code, look at what `standing` and `joined` say), before anything else.

## Planner (`wip/planner-situations`)

A situation is the whole belief; each reading goes on inside it. place-plan-test 9908 pass, 2 fail; frame-runtime-test 1810/0;
cutover-test 24/0; frame-runtime-cases-test 1207/0, but before the last two edits. Values equal the exhaustive ones for 12 readings and 3 steps,
and for all learned maps and 2 steps. Unlimited look-ahead was not compared exhaustively.
Red: `on-a-learned-map-it-goes-the-shortest-way-to-what-is-wanted`, rooms seed 5 (`place_plan_test.clj:2163`, `:2164`): stops at `:budget` with 40
situations, `left-along` up to .51 where .2 is allowed; the way taken is the shortest. Two signals were never tried at the goal there.
The architect does not allow looser limits (#251), so this needs a repair or a ruling. A decision takes 2.4 to 4.8 s there, before .2 s.
Not done: the 8 damaged copies, the cases test on the last state.

## Rules that hold with some looks only (`fix/usual-by-look`)

guarded-test 140/0; the two new tests were red before (14 of 28 checks); parity identical where no rule goes by a look. No other namespace was run.
False rules on the walk `wandered 2 256`: algebra now holds the true looks (148.57 nats; with the odd look 259.11). Places drops the two false rules but
holds `[:follow]=[:east]` everywhere at 309.27 (links only 368.91), which is false at the north places. Whether a cheaper true set exists was not priced:
run `fixed.clj places`. If one is cheaper the search misses it, and that is a defect.
Not done: 7 damages for the port, 11 for OR-4, the change in nats, the engine list. Merge only after these.

## Engine list

91 parts on a frozen copy of `feat/soft-senses` as it was at 17:30. After 51 parts: place-plan-test 3 failures (above) and one error in
grid-compiler-test, which read the old file name and is repaired in `e3c3e51`. The other 40 were still running when this was written; results go to
`/private/tmp/claude-501/s/993404456867/scratchpad/gates/sf3/results.txt`, which a reboot may clear. The jobs are in `dev/phase1/sf3.jobs`.

Scripts are in `dev/phase1/`, as they were used: they have paths of the scratch folder in them. Remove them before this branch is merged.

## To tell the architect (thread 181, last event 251, nothing sent since 250)

- The .003 of the hand calculation is explained: an averaging mistake and the engine bug `7702500`; now within .001.
- The split with its parity, the lost rule set found again (`273e208`), H9 and H10 closed.
- One changed expectation: in `covered_test`, `in-the-dark-the-agent-is-where-it-would-be-in-thought`, the features name the agent's own senses too.
- Rows of what was done in the dark are no longer filed; they are only paid for.
- The two red checks of the planner, and that no limit was changed.

## For the owner

- Rule 6 (a domain is a frame with its own rules) was added to issue #166 on 28 December, with the owner's yes.
- Bug in Jolt, not in holon: a function with a local of its own name that is called calls the function itself. Not reported yet.
