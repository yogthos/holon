# Does the agent steer toward health packs?

**Movement explains most of the survival result on this map.** The trained
players respond a little to pack direction. But replaying their moves on
a different layout without looking at the game worked about as well.

ViZDoom already labels visible objects. The [Doom adapter](../../src/doom/classify.clj)
converts those labels to health items and a target direction. This
experiment tests how the agent uses that information. It cannot tell us
whether an agent could learn to recognize a pack from screen pixels.

## What changed when we changed the clues?

We rebuilt the same 20 players chosen in the [retention study](../retention/README.md).
All 200 original game scores matched. We then gave each player 20 new
layouts. Across the six conditions, we ran 2,400 games on 400 distinct
starting layouts. The earlier 85.5% and the new 78% come from different
test games. All comparisons below use the new games.

| Player and inputs | Reached 450 | Rate | Mean score | Pickups per game |
|---|---:|---:|---:|---:|
| Trained, normal | 312/400 | 78.00% | 567.51 | 4.44 |
| Trained, packs hidden | 311/400 | 77.75% | 554.64 | 3.93 |
| Trained, pack directions reversed | 315/400 | 78.75% | 567.59 | 4.39 |
| Moves replayed from a different layout | 318/400 | 79.50% | 568.86 | 4.32 |
| Hand-written steering rule | 400/400 | 100.00% | 640.00 | 9.00 |
| Same rule, directions reversed | 98/400 | 24.50% | 392.96 | 1.31 |

- **Hiding packs** cost 0.51 pickups per game on average (paired 95%
  interval 0.05 to 1.06) and 4.45 map cells visited. It also changes
  the inputs to attention and memory. A movement change could explain
  the extra pickups. The mean score advantage for normal play was 12.87
  points (−4.50 to +31.68).
- **Reversing directions** preserved pack presence and apparent distance.
  Normal play scored 0.08 points lower on average (−10.85 to +10.33).
  By comparison, reversing directions cost the hand-written player
  247.04 points. The test can detect a player that relies on steering.
- **Replaying moves** preserved a player's patterns of turning and
  moving forward while removing all reaction to the current game.
  Normal play scored 1.35 points lower (−11.17 to +8.85). These data
  leave room for small benefits or costs. They give little reason to
  attribute most of the survival score to chasing visible packs.

## A small response to direction

In 6,313 decisions with just one off-center pack entry, we asked how
likely the player was to turn toward the real pack. We compared that
same turn with the same history of scenes reflected left to right for
packs only. This controls for a tendency to turn one way regardless of
what is visible. The agents actually played only the normal view in
this comparison.

Averaged equally over players, the probability was 52.58% with correct
directions and 50.26% with reflected directions. The difference was
**2.32 percentage points** (+1.00 to +4.01). It was positive for 18
of 20 agents. The median difference was 1.34 points, with two agents
above 9 points. A small directional response can coexist with nearly
unchanged survival rates.

Each starting layout had 17 packs. On this map, moving through enough
of the arena can work well. The next useful test would be to space
packs farther apart and measure whether the player approaches a visible
pack before it disappears. That would make incidental pickups less
likely. These findings apply to the selected players, this map and the
160-decision time limit.

[Protocol and commands](../../CUES.md) · [Summary](summary.csv) ·
[Paired differences](effects.csv) · [Per player](seeds.csv) ·
[Steering](steering.csv) · [Every game](episodes.csv)
