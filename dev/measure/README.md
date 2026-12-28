# Checks and measurements of the new core

Tools for the work on #146 and #164, not part of the engine.

```sh
dev/measure/run.sh x 72                                  # one check
xargs -P3 -L1 dev/measure/run.sh < dev/measure/all.jobs   # all, about 1.5 hours on 4 cores
xargs -P2 -L1 dev/measure/run.sh < dev/measure/cutover.jobs   # the two planners in 80 runs, under an hour
```

Not more than 3 at a time on 4 cores, or checks run into their time limit.

| kind | what |
|---|---|
| `m`, `l` | one test of `models_test`, of `links_test` |
| `v` | a whole test namespace |
| `a WORLD SEED` | the agent in a food world: rooms, shut-door |
| `x SEED` | signs, rooms in random order: found of 12, how often the sign was read first, steps, places of each thing |
| `t` | a test of `learning_test` that needs no old tracker (`a-shut-door-is-gone-round`) |
| `o CASE SEED` | objects benchmark |
| `b SEED` | signs in turn: what is believed when an episode begins |
| `r SEED` | recognition over 200 tries: steps and how often right |
| `c WORLD SEED [MOMENTS]` | the old planner against the new one, a line in `target/measure/frame_cutover-COMMIT.edn`. `c check` checks the measures |

To look into one case (run with `jolt -A:bench dev/measure/FILE ...` from the top):

- `signm.clj SEED`: signs in random order, what is believed at each step. Saves the memory to `target/measure/signmSEED.edn`
- `jump.clj FILE`: replays a saved memory, and shows each way learned from one thing to another and what else was likely then
- `rev.clj FILE`: goes through a saved memory once more, and shows the things known after
- `ways.clj FILE`: the ways between things. `starts.clj`: in which rooms episodes begin
- `saved/signm72.edn`: the memory with a way that is not there, from before the coordinates counted
- `plan.clj FILE THING X Y`: where each action leads from a place, as the planner is told
- `why.clj SEED`: what the planner makes of each action where the agent is stuck. `hold.clj SEED`: what the memory holds after learning
- `objects_by_surprise.clj SEED STEPS`: whether surprise alone finds what is an object, in a small world with known places (#166). Under a minute
- `filed.clj 72`, then `filed_right.clj`: which visit is filed under which room, against the true ones, and the first that went wrong
- `world_of_frames.clj signs|doors SEED EPISODES`: the definition of #166 on its own. One function files visits into rooms and what stands at places into frames, by surprise. 1 to 5 minutes
- New core (`src/holon/columns/frame_api.clj` and what it requires), all run with `jolt -A:test:bench`: `one.clj NAMESPACE TEST` (one test alone), `new_rooms.clj SEED` (five rooms that share looks), `new_doors.clj SEED` (a door in two rooms), `new_objects.clj CASE SEED EPOCHS STEPS` (the benchmark), `new_profile.clj` (where the time goes)
- `rules_first.clj plane|hexagons|stairs|call|clashes|fits|powers|rewriting SEED STEPS [search|drop]`: what a map costs if nothing is known but links to begin with, and each rule about signals has to pay for what it takes to say. The places are given. What was expected of it stands in the file, and what came of it. Run with `jolt -A:test:bench`, seconds for the rules that are listed, up to an hour with `search` or `drop`
- `maps.clj WORLD SEED STEPS`: the whole map the new core holds after one long walk against the true one, with nothing given but what it senses: which places it takes for one or holds twice, whether each frame has its true rules, what the walk costs as it is held and what the truth costs in the same code, and how much of the last quarter was foreseen. `maps.clj all` lists the 21 worlds, `slip-` before one lets every tenth signal do nothing. Run with `jolt -A:test:bench`, 10 seconds for 64 steps, a minute for 256
- `searches.clj WORLD SEED STEPS [VISIT]`: every search for rules twice, once as it is and once with each set of them gone through to its end, and whether both choose the same at the same price. For each that was left early it tells after how many steps and what it had cost by then. VISIT cuts the walk into visits of so many steps. Run with `jolt -A:test:bench`, 1 to 5 minutes
- `frame_cutover.clj WORLD SEED [MOMENTS]`: the planner on the old map against the one on places (PG-2). Both learn from the same walk, are asked the same, and set out from the same places for the same goal. Each run is a line of EDN. `check` holds the measures against numbers worked out by hand, `summary FILE ..` makes a table of the lines, `compare FILE FILE` tells what differs between those of two versions, `why WORLD SEED MOMENTS TOUR` what both think on the way, and `worlds` lists the worlds, each kind in rooms and in algebra. Seeds 21 to 23 are held out and refused. Run with `jolt -A:test:bench`, one to two minutes for 128 moments
- `proposals.clj SEED STEPS [WORLD ..]`: which rules a walk proposes once it was gone through by links alone, for each world whose name has WORLD in it, or for all: how much the first ones save, how many of them do not hold in the world and how many of those that do are missing, how much was not asked for, and how long it took. Run with `jolt -A:test`, 5 to 10 seconds for each world with 128 steps
- `all_walks.clj PLACES STEPS SEED`: what all that two signals may do among a few places is together, by links alone and by rules that hold there, with what it takes to say them and without. No more than 1 may come of it. Run with `jolt -A:test`, about a minute for 3 places and 16 steps
- `real_log.clj WORLD SEED MOMENTS [FILE]`: what an agent of `bench.learning` lives in a seeded world, as its map is told of it, [signal sensed] for each moment. Only the walk is made, by the runtime with the old map, so it is another one whenever that acts otherwise. Run with `jolt -A:bench`, seconds. `saved/real_log-rooms-37-160.edn` was written at `265c340`, 15 visits in the two rooms
- `real_log_told.clj FILE [BUDGET [MOMENTS]]`: gives such a log to `observe-transition` and prints a line of EDN: world, seed, moments, budget, seconds in all, the longest moment, and the log probability of all that came. The budget is EDN and handed on as it is. The seconds are those of the processor. Run with `jolt -A:bench`, 10 seconds to 6 minutes for the saved one, as the budget is
- `worlds.clj`: the worlds that these go through, not to be run itself
