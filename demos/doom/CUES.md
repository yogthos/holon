# Does the health agent use the pack locations?

## Protocol set before running

Rebuild the 20 players from the [checkpoint study](results/retention/selection/seeds.csv)
using the same training seeds (36–55), bonus and weight decay. Stop
at the previously selected round. Check the original ten test scores per
player before interpreting new results. Use 20 fresh games per player,
base seed 3000 + training seed with the usual episode offsets. Freeze
learning and disable all bonuses. Pair the starting pack layouts across
six conditions. No new checkpoint selection.

1. Normal observations, including the adapter's health items and bearing.
2. Hide every health item and clear health bearing and sector, including
   on reset, before attention, feature encoding and memory. Health levels
   and pickup feedback stay real. The game still contains all the packs.
3. Reflect all health items and the target direction left to right.
   Keep presence, distance and centered items intact.
4. Replay the same player's normal moves from the next game, wrapping
   game 20 back to game 1. If the source died earlier, repeat its moves
   from the beginning. This player gets no feedback at all.
5. A hand-written player moves forward and turns toward the reported
   pack, periodically turning when none is visible.
6. The same rule with reflected directions. These two measure whether
   the test can detect deliberate steering on this map.

Primary comparisons are normal minus hidden and normal minus reflected
mean game score. Also compare pickups, the 450-point target rate and
replayed moves. Report paired differences and descriptive 95% intervals
by resampling the 20 training seeds together with their games, using
the retention study's bootstrap. A small observed difference cannot
establish exact equality.

For a direct steering check, replay the normal player's stream of
observations through a second memory with pack positions reflected.
When there is just one item entry and it is a pack to one side, compare
the probability assigned to turning toward the true pack in the two
views. Restricting to one entry removes competition for attention.
Compare probabilities before action sampling, averaging within player
then across players. A fixed turn preference alone gives zero difference.
This checks response to directional cues, not recognition from pixels.

## Reproduction

Set up the [Doom demo](README.md) and its ViZDoom environment. From the
repository root run the standard-library Python driver with Python 3.11+
and Jolt on PATH. Four parallel processes are optional.

```sh
python3 demos/doom/cues.py target/cues target/cues-report --jobs 4
```

The driver reads the previously chosen rounds and their original game
scores from the committed retention CSVs. It rebuilds each player and
checks all ten scores exactly. It reuses local trial JSON in the first
directory. Change that directory to start over after changing code or
simulator. The second directory receives the five [reports](results/cues/README.md).
For just one player, run `jolt -m doom.cues 36 30 ../../target/cues-smoke/36.json`
from `demos/doom`.

The adapter uses ViZDoom labels at 160×120. Each health item entry
represents a screen sector and distance band, so multiple packs can
share an entry. The target is the pack in the closest apparent distance
band with the smallest absolute bearing. Reflection changes each sector,
item key, item code and the sign of the target bearing. The test leaves
all real pickups and health changes in place. The two scripted controls
move forward every step, turn left or right for an off-center pack,
go straight for a centered pack and turn left for three of every twelve
decisions when no pack is present.

The simulator resets with seed `3000 + training_seed + 1000003 * episode`
for zero-based episodes. Each trial verifies the sorted starting Medikit
coordinates against normal play for all five comparisons. The driver
also checks that no two starts have the same layout. In the game log,
`visible` counts decisions with any visible pack, `offside` counts the
one-entry, off-center subset, and `toward` and `reflected` sum the two
turn probabilities on that subset. These fields apply only to normal play.
Paired intervals use 10,000 bootstrap resamples with seed 20261217.
