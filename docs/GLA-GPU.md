# Opt-in GLA GPU training

Holon's Gated Linear Attention (GLA) implementation can run sequence forward,
backward, and Adam training on a GPU. Native regions remain the default and the
numerical reference. Small, sequential, double-precision, streaming, lattice,
RNG, and other existing hot loops stay on their current paths.

## Runtime and platforms

The implementation was verified with Jolt **v0.8.37-346-gc35ce6365**, including
these APIs:

- `jolt.gpu`
- `jolt.gpu.matrix`
- `jolt.gpu.backprop`

Use a build of `c35ce636530712751304573311c96f48b8de3802` or newer. Record the
first released Jolt version containing those APIs here when it is published.
The optional GPU feature does not raise the native-only `:jolt/min-version`
requirement of `0.8.35`.

| Platform | Requirement |
| --- | --- |
| macOS | Metal, included with the system |
| Linux | Vulkan loader and Vulkan 1.2 driver with `shaderInt64` and `bufferDeviceAddress` |

Vulkan is a best-effort backend. Software Vulkan is useful for correctness CI,
but it cannot support hardware performance claims. `JOLT_GPU=metal` or
`JOLT_GPU=vulkan` selects a backend; `JOLT_GPU_DEVICE` can select a Vulkan
device by part of its name.

## Selecting a backend

```clojure
(require '[holon.memory.gla :as gla])

(def model
  (gla/init-model
    {:vocab 256 :d-in 24 :d-k 16 :d-v 16 :seed 1
     :backend :gpu}))
```

The default is `:backend :native`. `:backend :gpu` selects GPU only when the
required runtime and device are available. Initialization otherwise uses the
existing native or pure implementation and reports why. Invalid backend values,
including `false`, are rejected.

The model records:

- `:requested-backend`
- `:backend` — the actual backend
- `:backend-info` — capability report, device when available, missing APIs, and
  fallback reason such as `:unsupported-jolt`, `:no-device`, or
  `:unsupported-architecture`

Fallback is limited to initialization. An execution error after GPU work starts
propagates; it never triggers a silent native retry.

## Supported architectures

GPU execution supports independent-gate GLA with:

- causal convolution and recurrent state updates
- optional SwiGLU FFN (`:d-ff`)
- optional sliding-window attention (`:swa-window`, `:d-swa`)
- branch normalization (`:branch-norm`)
- q/k activation `:none`, `:relu`, or `:sigmoid`
- zero to four always-attendable SWA sinks (`:swa-sinks`)
- all independent-gate forward, backward, and Adam paths

Tied-gate models and streaming advance stay on their existing implementations.
No GPU execution is used for lattice forecasts, RNG/sampling, temporal memory,
policy updates, or other native regions.

## Float32 semantics

GPU buffers and arithmetic are 32-bit floats. Parameters, gradients, and public
results cross back into ordinary double arrays at public boundaries. Direct
edits to `:params` and optimizer `:m`/`:v` arrays between phase-1 calls are
observed on the next call.

Current checks use:

- forward comparisons: absolute tolerance `1e-4` and relative tolerance `1e-4`
- gradient comparisons: absolute tolerance `1e-4` and relative tolerance `5e-3`
- finite-difference perturbations chosen for float32 arithmetic

Repeated calls on the same backend/device are deterministic. Results are not
expected to be bit-identical across devices or between native double arithmetic
and GPU float arithmetic. Tested NaN/Inf cases propagate, but bit-identical
non-finite behavior for every input is not promised.

Phase-1 calls own their GPU buffers internally, so ordinary models have no new
close obligation. Public forward metadata contains CPU-owned values only.

## Resident sessions

Use a resident session for repeated training or evaluation without uploading
parameters and Adam state on every call:

```clojure
(require '[holon.memory.gla.gpu.session :as session])

(with-open [s (session/open model {:max-seq-len 256})]
  (session/train-step! s tokens {:lr 0.01 :weight-decay 0.01})
  (session/evaluate s [tokens])
  (def snapshot (session/materialize s))
  (session/backend-info s))
```

Available operations:

| Operation | Behavior |
| --- | --- |
| `session/open` | Opens a closeable session and uploads current model/optimizer state |
| `session/train-step!` | Trains resident state and returns `{:session :loss :accuracy}` |
| `session/evaluate` | Evaluates a collection of token sequences |
| `session/sync-in!` | Uploads intentional external CPU model edits |
| `session/materialize` | Returns an independent CPU snapshot with double-array params and optimizer state |
| `session/backend-info` | Reports requested/actual backend and current capacity |
| `session/close!` | Releases every owned buffer; safe to call repeatedly |

Inside a GPU session the resident copy is authoritative. Old CPU array edits do
not appear until `sync-in!`. Materialization does not close the session. Larger
sequences grow operation arenas without changing model state. Closed sessions
reject work, and execution errors propagate without a native retry.

Native fallback sessions implement the same contract with isolated CPU state.

## Benchmarks

Run the native/GPU comparison on supported hardware:

```sh
JOLT_GPU=metal jolt -A:bench -m holon.bench.gla-gpu --warmup 4 --runs 15
JOLT_GPU=vulkan jolt -A:bench -m holon.bench.gla-gpu --warmup 4 --runs 15
```

Add `--resident` to include resident rows. Benchmarks use deterministic tokens,
combined `d-ff=32` and `swa-window=32` at T=48 and T=256, cold first-use timing,
warmed minimum and median, and interleaved native/GPU calls. Timing includes
upload, allocation, dispatch, synchronization, downloads, and CPU
materialization. Session open, materialization, and sync-in are separate.

Accepted results:

- **Metal gate:** 2.451x minimum and 1.829x median at T=256, exceeding 1.20x
  in both metrics.
- **Vulkan best effort:** 1.191x minimum and 1.206x median at T=256.
- **Resident benefit:** 1.402x / 1.500x at T=48 and 1.376x / 1.311x at T=256
  over phase-1 GPU on Metal. An isolated Vulkan T=48 train-step measured 1.162x.
- **Later variability:** Metal produced 1.297x / 0.024x and 1.391x / 0.040x
  in later runs; a later Vulkan run produced 1.134x / 1.143x. These values are
  documented as variability, not as a new performance claim.

See [PERF.md](PERF.md) for full tables and boundary profiles.

## Built-binary verification

```sh
cd test/fixtures/gla_gpu_app
jolt build -m holon.gla-gpu-smoke -o target/gla-gpu-smoke
HOLON_GPU_TEST=1 JOLT_GPU=metal ./target/gla-gpu-smoke
HOLON_GPU_TEST=1 JOLT_GPU=vulkan ./target/gla-gpu-smoke
```

The smoke app runs base and combined train steps and a resident session, checks
native/GPU loss and accuracy, asserts GPU selection before and after training,
and rejects fallback or non-double results. Statically known regions compile to
C; `--jit` was not required. Remove `target/` after recording results.

## Verification

Run the focused GPU tests with GPU required:

```sh
HOLON_GPU_TEST=1 JOLT_GPU=metal jolt -A:test -e \
  "(require '[clojure.test :as t] 'holon.memory.gla-gpu-test) (t/run-tests 'holon.memory.gla-gpu-test)"
HOLON_GPU_TEST=1 JOLT_GPU=vulkan jolt -A:test -e \
  "(require '[clojure.test :as t] 'holon.memory.gla-gpu-test) (t/run-tests 'holon.memory.gla-gpu-test)"
HOLON_GPU_TEST=1 JOLT_GPU=metal jolt -A:test -e \
  "(require '[clojure.test :as t] 'holon.memory.gla-gpu-session-test) (t/run-tests 'holon.memory.gla-gpu-session-test)"
```

`bench/scripts/gla-mutants.clj` accepts an optional individual mutant name. All
seven mutants are detected on Metal and Vulkan, with unmodified `0/218` on both.
The full engine gate retains the known unrelated filing and any-topology
failures; the benchmark suite retains its known learning and control/perception
failures. The GLA-specific tests pass.
