# Checks and measurements of the new core

Tools for the work on #146 and #164, not part of the engine.

```sh
dev/measure/run.sh x 72                                  # one check
xargs -P3 -L1 dev/measure/run.sh < dev/measure/all.jobs   # all, about 1.5 hours on 4 cores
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
- New core (`src/holon/columns/frames.clj`), all run with `jolt -A:test:bench`: `one.clj NAMESPACE TEST` (one test alone), `new_rooms.clj SEED` (five rooms that share looks), `new_doors.clj SEED` (a door in two rooms), `new_objects.clj CASE SEED EPOCHS STEPS` (the benchmark), `new_profile.clj` (where the time goes)
- `link_cost.clj stairs|call SEED STEPS`: what two linked frames cost against what the new core holds, by one scoring function, and which place of the world is held where. Run with `jolt -A:test:bench`, half a minute
- `two_ways.clj fits|clashes SEED STEPS`: two ways by one signal between two rooms. What the new core finds, by the grid of the walking signals and with one more axis, against what the truth costs in the same code, and which ways are missing or invented. Run with `jolt -A:test:bench`, under 3 minutes
- `true_grid.clj line|plane|hexagons|cube|stairs|call|fits|clashes SEED STEPS`: the true grid against the one `relations/search` finds, priced by the new core, and why each relation was not taken. Run with `jolt -A:test:bench`, 20 seconds for a line, 2 minutes for a plane, longer for more signals
- `rules_first.clj plane|hexagons|stairs|call|clashes|fits|powers|rewriting SEED STEPS [search|drop]`: what a map costs if nothing is known but links to begin with, and each rule about signals has to pay for what it takes to say. The places are given. What was expected of it stands in the file, and what came of it. Run with `jolt -A:test:bench`, seconds for the rules that are listed, up to an hour with `search` or `drop`
- `maps.clj WORLD SEED STEPS`: the whole map the new core holds after one long walk against the true one, with nothing given but what it senses: which places it takes for one or holds twice, whether the grid is the true one, what the walk costs as it is held and what the truth costs in the same code, and how much of the last quarter was foreseen. `maps.clj all` lists the 21 worlds, `slip-` before one lets every tenth signal do nothing. Run with `jolt -A:test:bench`, 10 seconds for 64 steps, a minute for 256
- `searches.clj WORLD SEED STEPS [VISIT]`: every search for a grid twice, once as it is and once with each grid gone through to its end, and whether both choose the same at the same price. For each grid that was left early it tells after how many steps and what it had cost by then. VISIT cuts the walk into visits of so many steps. Run with `jolt -A:test:bench`, 1 to 5 minutes
- `worlds.clj`: the worlds that both go through, not to be run itself
