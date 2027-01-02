# Generic sensory encoder/decoder layer

`holon.sensory` is an opt-in, domain-generic layer for turning raw sensory
streams (frames/images, audio samples, numeric signals, packet/event records
and custom caller adapters) into canonical, deterministic SDR observations
that compose into `holon.agent.features` spaces and the shared engine feature
descriptor. It changes no engine defaults and requires no global registry.

## Adapter specification and lifecycle

An adapter is a plain map returned by a constructor function (or supplied by a
caller) and passed explicitly to `holon.sensory/open`:

```clojure
{:id :my-sensor                  ; required keyword
 :modalities [:custom]
 :describe {:blocks {:ticks 16}} ; static map or (fn [state] map)
 :reset (fn [opts] {:n 0})       ; optional initial state factory
 :observe (fn [state input]      ; required (or :encode)
            [state' raw-observation])
 :encode (fn [state input] ...)  ; optional; falls back to :observe
 :decode (fn [observation] ...)  ; optional decoder
 :close (fn [state] ...)}        ; optional cleanup callback
```

`open`, `describe`, `observe`, `encode`, `reset`, `close` and `decode` are the
lifecycle API. State is immutable data returned from callbacks; `observe` and
`encode` advance `:step` and return `[instance' observation]`. A closed
instance rejects `observe`/`encode`/`reset`; `close` is idempotent. Custom
adapters are first-class: pass any spec into a pipeline and fuse it with
built-in modalities.

## Observation schema version 1

Every observation is canonicalized by `holon.sensory/canonical-observation`:

```clojure
{:schema-version 1
 :sensor :sensor-id
 :step 1
 :block-order [:audio/bands :audio/energy]
 :blocks {:energy {:modality :audio :width 8 :sdr <long-array>}}
 :sdrs {:energy <long-array>}
 :scalars {:rms 0.41 :energy 0.41}
 :events [{:kind :onset :bands [0] :strength 0.41}]
 :modalities [:audio]
 :modality-masks {:audio <long-array bitset words>}
 :metadata {...}}
```

Blocks are validated descriptors (`:modality` keyword, positive integer
`:width`, sorted unique active-bit long-array within `[0,width)`). Scalars
must be finite numbers with keyword keys; events are deterministic vectors;
metadata is a map. `:modality-masks` are bitset words over `:block-order`
and `modality-block-ids` decodes them. `validate-observation` rejects wrong
schema versions and malformed observations.

## Built-in adapters

- `holon.sensory.visual/adapter` — tiled visual/grid/frame encoder. Validates
  width, height, channels, grid, pooling (`:mean`/`:max`), `:value-range` and
  buckets. Pools local mean/contrast and computes a per-tile change channel
  versus the previous frame, emitting sparse deterministic bucket SDRs in
  blocks `:tile-mean`, `:tile-contrast`, `:tile-change` with motion events
  above `:event-threshold`. Change blocks are thresholded by
  `:change-threshold` (default 0.01): tiles at or below the threshold emit no
  bucket-0 bits, so static frames produce empty change SDRs instead of
  constant background bits drowning moving targets; higher-threshold/moving
  behavior remains configurable. Decoding returns approximate tile grids.
  `:features`, `:color` add more, see below.
- `holon.sensory.audio/adapter` — framed mono/multichannel audio encoder with
  configurable `:frame-size`/`:hop` buffering, deterministic Goertzel spectral
  band energies (normalized relative shape) and amplitude-weighted onset
  deltas. Blocks: `:energy` (RMS bucket), `:bands`, `:onset`; events report
  onset bands/strength. No external dependencies; decoder returns bucket
  estimates and onset bands. Channels are averaged for these. With `:binaural`
  two channels are the ears of a head, see below.
- `holon.sensory.network/sample-adapter` — numeric sample/window stream:
  `:value`, signed `:delta`, `:count`, `:rate` SDRs plus mean/min/max/spread
  scalars and step-change events.
- `holon.sensory.network/event-adapter` — packet/event records with
  configurable field names (`:time-field`, `:bytes-field`, `:kind-field`):
  `:count`, `:bytes`, `:rate`, `:inter-arrival` histogram, signed
  `:delta-count`/`:delta-bytes` and optional `:kinds` class histogram; rejects
  non-finite times, negative bytes and out-of-order stream timestamps.

All built-in blocks use modality `:visual`, `:audio` or `:network`; add any
custom modality with a custom adapter spec. Doom frame/entity extraction and
wiring stay under `demos/doom`, not this generic layer.

## Structure in pictures

Mean and contrast say nothing about what is inside a tile: upright and lying
stripes give the same bits. `:features` of the visual adapter, a set and empty
by default, adds blocks that do. `holon.sensory.image` has the operations.

- `:wavelet` — the strongest bright and the strongest dark detail per tile, at
  up to four `:scales`.
- `:edges` — the strongest edge per tile in four directions. In each tile only
  the main directions count, or every corner would show as a slope.
- `:salient` — where the `:max-salient` points are that stand out most, by scale
  and sign. The points are also in the metadata under `:salient`, strongest
  first, for whoever wants to direct attention.

With `:color :rgb` (3 channels) luminance is weighted by BT.601, and the
wavelet also looks at the blue and red difference (`:wavelet-blue`,
`:wavelet-red`). Edges use the gradients of all channels in any case, so a
border between two colors of the same brightness is seen.

Strength is relative to what is usual in the frame, with a floor. So the bits
change little with the light, and an empty frame has none.

The wavelet is the starlet, an undecimated B3 spline transform. Haar, as in
wavescope, drops positions, so its values change when a thing moves by a pixel;
it did worse below. A Mexican hat would do much the same, but the starlet is
separable and its bands add up to the picture. Either is even: it peaks inside
things and beside edges, never on them, hence the separate gradient.

### Does it help?

4835 ViZDoom frames of 80x60 in color, 240 episodes of random play in four
scenarios. Five tasks: which fifth of the view the biggest monster or medikit
is in, or what kind of monster it is. A classifier on the bits is trained on
two thirds of the episodes. Mean balanced accuracy on the rest, for nearest
neighbors by overlap and for a linear readout, on frames as they are, dimmed to
60 %, and with noise (sd 0.04):

| adapter | bits | neighbors: clean, dim, noise | linear: clean, dim, noise | mean |
|---|---:|---|---|---:|
| grey, as before | 192 | 0.43 0.36 0.44 | 0.46 0.38 0.47 | 0.42 |
| three channels, as before | 768 | 0.60 0.37 0.55 | 0.57 0.43 0.58 | 0.52 |
| grey, all features | about 360 | 0.74 0.69 0.67 | 0.81 0.70 0.69 | 0.72 |
| `:color :rgb`, all features | about 990 | 0.78 0.75 0.69 | 0.82 0.76 0.70 | 0.75 |

The features were chosen on other frames, except for color and the main
directions. What kind of monster it is stays hard for the linear readout when
the light is dim or noisy (0.34 to 0.52, where 0.33 is chance). Tried and left
out: mean instead of peak per tile, mean chroma per tile, a finer grid of means
(more bits, no better), and edges around the most salient points.

This is about what the bits tell. Whether a Doom agent plays better with them
has not been tested; an earlier convolutional front end did not help
(`PHASE8-RESULTS.md`).

The whole agent can use them: in the `:things` world of
`holon.bench.learning` only the way the stripes run tells what to do.

## Where sounds come from

`(audio/adapter {:channels 2 :binaural {} :frame-size 256 :hop 128})` takes the
channels for the left and the right ear. Each input says how far the head is
turned to the right, in radians: `{:samples [l r l r ...] :yaw 0.5}`. Without
`:yaw` the head is where it was. `holon.sensory.binaural` has the model.

- The far ear hears a sound later, which is a shift in phase, and softer, as it
  is in the shadow of the head. The first counts below 1500 Hz, the second
  mostly for high sounds. The head is a sphere (Brown and Duda 1998).
- A sound ahead and its mirror image behind give the same cues. So the adapter
  has a belief over 72 directions, in the frame that the head turns in, and
  every frame of sound adds what it tells from where the head is. A mirror image
  moves when the head turns and the source does not, so a turn tells which is
  which.
- Blocks: `:time-difference` and `:level-difference` (per band) are the cues.
  `:direction` has bits for every direction a source may be in, two while front
  and back are open. `:bearing` is the same as seen from the head.
- Scalars `:source-direction`, `:source-bearing` and `:source-certainty` are of
  the likeliest source. All are in the metadata under `:sources`.
- Some games give the ears different levels but no delay (ViZDoom does). No
  option is needed for that: the levels outweigh the missing delay. Leaving
  timing out was tried on such sounds, white and low, with the head still and
  turning, and made no difference beyond 0.01 in how far to the side a sound is
  heard (mean error 0.15 to 0.17, where 1 is a quarter turn).
- `:elsewhere? true` in an input says that the agent was put somewhere else. The
  belief starts anew. Else it fades slowly (`:forget`).

`binaural/hear` makes what two ears hear of a sound, for simulated worlds.

150 random directions each, 64 ms of white noise per head position:

| | median error | front and back told apart |
|---|---:|---:|
| still head | | 53 % |
| one turn by 10 degrees | 1.0 | 100 % |
| one turn by 30 degrees | 0.9 | 100 % |
| the same, head 15 % smaller than believed | 3.2 | 100 % |
| the same, noise in each ear 10 dB below the sound | 2.6 | 98 % |
| the same, noise 3 dB below | 17.8 | 67 % |

Front and back are counted for sources more than 15 degrees from the side.
These numbers are from the simulated head, which is also the one believed in,
apart from its size. Real recordings have not been tried.

Limits: it is made for one source, and several at once have not been tried.
Height, the outer ear and echoes are not modelled. Nor is noise nearly as loud
as the sound, so more turns do not help against it.

In the `:sounds` world of `holon.bench.learning` food is where the sound is,
ahead or behind. The agent learns to turn its head first and then go.

## Composition, fusion and engine integration

`make-pipeline` opens named sensor entries and `pipeline-observe` /
`pipeline-encode` fuse their observations into one canonical observation with
sensor-prefixed block/scalar ids (`:cam/tile-mean`, `:mic/energy`, ...),
concatenated events tagged with `:sensor`, per-sensor metadata, combined
modalities and modality masks. `pipeline-reset` and `pipeline-close` cover the
whole pipeline lifecycle. The runtime resets its pipeline when an episode ends,
after the final frame, so the state of an adapter lasts for one episode and
timestamps may start over. `fuse-context` merges extra blocks/scalars/events
(needs, phase, event context) without colliding block ids.

To consume observations with existing engine APIs:

```clojure
(def space (features/make-space
             (sensory/observation->feature-blocks
               fused {:extra-blocks [{:id :need-level :kind :scalar
                                      :scalar {:min 0.0 :max 1.0 :w 5 :buckets 5}}]})))
(def phi (sensory/observation->features fused-with-needs space)) ; sorted long-array
```

`observation->features` validates block/scalar bounds through
`holon.agent.features` (`encode-bits`/`encode-scalar`/`union`) and produces
feature indices for policy/Q/TM/region/agent consumers. `observation->flat-sdr`
packs blocks into disjoint offsets (cumulative block widths in canonical
block order) with bounds checks. `sensory/decode` calls an adapter's optional
decoder.

## Determinism, bounds and performance

Tests in `test/holon/sensory_test.clj` cover schema/bounds rejection, adapter
lifecycle, custom first-class adapters, visual/audio/network determinism,
framing/hop, change/onset/event detection, pipeline/context fusion, feature
space consumption through policy and `holon.agent.loop`, and a performance
smoke bound. `bench/src/holon/bench/sensory.clj` provides a synthetic
throughput benchmark (`jolt -M:bench -m holon.bench.sensory`); the bench suite
runs a smoke test. Long-array SDRs compare by content via `block-sdr`/`vec` or
`observation->flat-sdr`.

## Spatial displacement hint semantics

`holon.spatial/parse-hints` validates and canonicalizes `:displacement`
entries (`:from :to :kind :delta :weight`), `displacement-affinity` maps them
to symmetric affinity edges with weight `w / (1 + ||delta||)`,
`hint-affinities` exposes `:displacement`, `combine-affinities` accepts it
with an explicit weight (default 0 keeps the pre-registered S1 source weights),
and `scramble-hints` permutes endpoints too.
