# Vendored Parametric UMAP

This directory contains code downloaded from:

https://github.com/fcarli/parametric_umap/tree/main/parametric_umap

Repository: https://github.com/fcarli/parametric_umap

Pinned upstream commit: `8edcbe3e7bfea442ff9bf7ff39738943dc31e1c6`.

Immutable source:
https://github.com/fcarli/parametric_umap/tree/8edcbe3e7bfea442ff9bf7ff39738943dc31e1c6/parametric_umap

Copyright (c) 2024, Francesco Carli. Distributed under BSD-3-Clause; the original
copyright notice, conditions and disclaimer are preserved in `LICENSE`.
Source provenance and local modifications are maintained in this Markdown file.
This is a locally modified, unofficial implementation, not the
TensorFlow implementation distributed by umap-learn and not an upstream endorsement.

## Local module layout

Training uses GeoTrinity's shared `ConstantLR` policy with the configured learning
rate throughout fitting. No warmup, plateau monitoring or extra monitoring
forward passes are performed. Scheduler metadata records `strategy=constant`.

The package contains exactly six Python files, including its entry point:

| Local module | Responsibility | Consolidated sources |
| --- | --- | --- |
| `__init__.py` | Public exports and version/source identity | Package entry point |
| `parametric_umap.py` | Native estimator, GeoTrinity adapter, inference and checkpoints | Upstream `core.py`; local `adapter.py` |
| `model.py` | MLP, fitted curve and differentiable objectives | Upstream `models/mlp.py`, `utils/losses.py`; local `curve.py` |
| `training.py` | Feature storage, training loop, budgets, diagnostics and provenance | Upstream training code and `datasets/covariates_datasets.py`; local `provenance.py` |
| `edge_sampling.py` | Positive pools, conditional negatives and reusable buffers | Upstream `datasets/edge_dataset.py` with local adaptations |
| `graph.py` | Exact kNN, fuzzy memberships and bounded graph cache | Upstream `utils/graph.py`; local `graph_cache.py` |

The previous eleven functional modules plus `__init__.py` are consolidated into
these six files. No forwarding modules or compatibility aliases remain for the
removed internal paths. Repository callers, tests and benchmark hooks use the
new owners. `LICENSE` and this document remain alongside the code.

The package lives under `src/geotrinity/parametric_umap`. Public imports remain
`from geotrinity.parametric_umap import ParametricUMAP, find_ab_params, clear_graph_cache`.
The native module path `geotrinity.parametric_umap.parametric_umap.ParametricUMAP`
is retained. The GeoTrinity adapter is now
`geotrinity.parametric_umap.parametric_umap.VendoredParametricUMAP`.
External top-level parametric_umap installations do not affect backend resolution;
there is no top-level package alias. Tensor-state checkpoints keep their schemas
and network state keys, and do not depend on the internal module moves.

Dependencies run from the estimator/adapter through the training engine to the
mathematical model, edge sampling and graph modules. FeatureStore and
implementation_metadata live in training.py; graph cache ownership is in graph.py.
Source fingerprints cover all six Python files and intentionally change after
this reorganization. Sampling, RNG order, numerical precision, optimizers and
training schedules are unchanged by these moves.

## Internal names and Torch implementation

`FeatureStore` replaces VariableDataset and stores a detached feature tensor;
unused sparse lookup and external-index mapping classes/methods are removed.
`EdgeSampler` replaces EdgeDataset. It uses only Torch for repeat counts, the
integer repeat pools, round traversal and conditional negative draws. NumPy sampler and
permutation branches are removed. `iter_positive_batches` is the single batch
iterator; `sample_negative_rows` and `sample_negative_edges` use local
Torch generators. The benchmark reference is now explicitly a CPU Torch loop.

Graph work is split into `exact_knn`, `compute_knn_scales`,
`build_directed_memberships`, `symmetrize_memberships`, and `build_fuzzy_graph`.
kNN outputs are CPU Torch tensors; conversion to NumPy occurs only when
constructing the retained SciPy sparse graph interface. All graph weight and
scale calculations are local Torch operations. The unused tolerance argument is removed.

The estimator in `parametric_umap.py` owns input validation, network initialization,
RNG state protection, inference and native save/load. `training.py` receives the
network, explicit `TrainingOptions` and a `TrainingResult`; it owns graph/sampler
setup, endpoint encoding, optimizer/finite checks, the training loop and history.
It does not import the estimator or GeoTrinity adapter. `model.py` owns the MLP, fitted curve and both the
curve/correlation primitives and `compute_batch_loss`, including detached batch
loss statistics. The estimator publishes live training results before invoking
the existing `(backend, completed_epoch)` callback and retains partial diagnostics
if training raises. The adapter accesses the unwrapped MLP through the public
read-only `network` property, which also handles compiled models.

Training inputs, normalization and feature storage use Torch throughout. Native
transform and fit_transform return CPU Torch tensors, including empty inputs.
Callers needing NumPy arrays must explicitly convert the output. The adapter
saves normalization means as CPU tensors and still reads old NumPy means via
torch.as_tensor; tensor state keys and checkpoint format versions are unchanged.
The source fingerprint includes `training.py`; reorganizing the source changes
the fingerprint without changing sampling, loss, optimizer or checkpoint schemas.
MLP layer names are unchanged.

## Local Torch replacements for umap-learn kernels

The rules and curve target for local smooth_knn_dist,
compute_membership_strengths, and find_ab_params are adapted from umap-learn
0.5.12, Copyright (c) 2017 Leland McInnes, under BSD-3-Clause:
https://github.com/lmcinnes/umap/blob/release-0.5.12/umap/umap_.py
The corresponding copyright/license notice is retained in LICENSE.

`graph.py` implements 64-iteration, masked per-row smooth-kNN search, the
1e-5 convergence tolerance, nonzero-distance rho interpolation and 1e-3 sigma
floor rules in Torch. It processes row blocks and returns float32 scales.
Membership strengths preserve self-edge zeros, missing (-1) neighbors,
zero-sigma behavior and optional bipartite/distance outputs. Floating-point
reduction/exp differences are checked with tolerances, not bitwise equality.

`model.py` fits the same 300-point target on [0, 3*spread] using deterministic
CPU float32 Torch L-BFGS. Positive log parameters and normalized distances keep
the fit conditioned across spreads. Fits are cached, validated for finite
positive parameters, residual and gradient convergence. SciPy curve_fit's
optimization trajectory is not reproduced. Supported min_dist is [0, spread].
Runtime Parametric UMAP imports no official umap module. Official imports occur
only in test reference comparisons, with a narrowly scoped optional-TensorFlow
warning filter. Non-parametric UMAP in GeoTrinity still uses umap-learn.
SciPy sparse graph storage remains the sole local `.numpy()` conversion boundary. The training budget, projection architecture and logit loss are unchanged.

## Torch scalar operations and output types

Runtime modules and the GeoTrinity adapter no longer import math or NumPy.
Finite checks, logarithms, exponentials, floor and curve parameter recovery use
Torch. Scalar logit constants are validated/computed once per curve on CPU and
cached, avoiding new batch-level GPU synchronizations. Python scalars remain
for configuration, logging and cache keys. Native projection methods return CPU
Torch tensors; no implicit NumPy output is produced. The remaining graph COO
conversion uses tensor.numpy only to construct the SciPy sparse matrix, keeping
the existing graph interface and avoiding expensive Python-list intermediates.
This does not remove SciPy's/GeoTrinity's transitive NumPy dependency.

## Local changes

- Add `hidden_dims` to support different widths at each layer and an optional
  GELU activation. Retain upstream uniform-width/ReLU defaults for direct users.
  Native `save`/`load` preserves these new architecture fields.
- Native `save`/`load` also preserves `n_neighbors`, `n_epochs`, `batch_size`,
  `learning_rate` and `compile_model`. Old checkpoints lacking these fields use
  the original constructor defaults. Weights are restored into the unwrapped
  network, including when compilation is enabled. Optimizer and RNG states are
  not saved; a subsequent fit starts a new optimizer rather than exact resumption.
- Correct low-dimensional similarity to
  `q = 1 / (1 + a * (sum((yi - yj)**2))**b)`.
  Upstream used an L^(2b) norm and omitted the corresponding distance power.
  Train with logits and `BCEWithLogitsLoss`, not probability clipping:
  `logit = -log(a) - b*log(squared_distance + 1e-12)`.
  Evaluate directly in log space to avoid power overflow. The smooth
  squared-distance offset gives finite derivatives at zero even for b < 1;
  unlike a hard clamp it retains gradients for small nonzero separations.
  The effective probability is `1 / (1 + a*(squared_distance+1e-12)**b)`.
  Only the squared-distance offset remains; the former additive 1e-6 in the
  logit denominator is removed. Metadata records distance_squared_epsilon=1e-12
  and logit_epsilon=0 in loss_config. Exact coincidences
  still have zero coordinate gradient. The probability helper uses the same
  logits, but training never reconstructs q before evaluating the loss.
- Remove FAISS and its macOS import/environment workarounds; validate finite data and k.
  Checkpoint inference needs only the network and fixed transforms.
- Accept CUDA/gradient-tracked tensor inputs through explicit detach/CPU
  conversion, validate projection batches and support empty test batches.
- Add finite-loss/gradient checks and per-epoch history.
- Add an optional epoch callback for intermediate diagnostics/checkpoints.
  The GeoTrinity adapter exposes an inference snapshot and restores training mode
  after the callback; it does not change the training schedule or graph budget.
- Compute optional correlation targets per batch, without a whole-graph
  distance cache. Skip them and the correlation loss when its weight is zero.
- Replace graph weights and edge sampling with umap-learn-compatible semantics:
  k includes self, explicitly placed first even with duplicate ties; exact PyTorch
  neighbors feed local Torch `smooth_knn_dist` (64 iterations, local connectivity
  1, official minimum sigma) and `compute_membership_strengths`, then fuzzy union.
- Positive edges use hard labels of one. Prune below max_weight / graph_epochs,
  then traverse a shuffled pool with exactly floor(graph_epochs * weight)
  occurrences of each edge, without replacement across the complete pass.
  Native graph_epochs=None follows n_epochs; the GeoTrinity adapter uses
  layout_epochs for both budgets for backward compatibility. An explicit positive integer
  fixes the edge budget independently of the number of reporting/training rounds;
  there is no implicit fixed 500/200 graph budget.
- Generate five negatives per positive from current-batch unique destination IDs,
  sampled uniformly with replacement after excluding the source ID and that
  positive edge's destination ID. Repeated destination IDs are deduplicated.
  Other graph neighbors remain eligible. A nonempty candidate set yields exactly
  five draws, which may repeat; an empty set yields masked placeholders and
  positive-only loss for that anchor. This differs from official batch permutation.
  Encode each positive endpoint once and reuse its embedding for negatives.
  Destination IDs are sorted and compacted once per batch. Each source's two excluded IDs
  define at most two intervals, found with searchsorted. Float64 uniform ranks
  over the remaining unique destinations skip these intervals and map back to batch rows.
  Work is O(B log B + B*K), storage O(B + B*K), with no B-by-B candidate matrix
  or rejection loop. Equal-sized batches are processed in groups (default eight)
  with each batch retaining its own destination pool. Sorting, interval lookup,
  random ranks and gather scratch are reused through out buffers. Group size is
  capped by a conservative 64 MiB scratch estimate; if a single batch itself is
  larger, that batch's necessary storage is still allocated. Scratch entries are
  evicted when their combined allocation would exceed the cap. Output masks and
  BCE buffers remain separate until every backward in the round has finished. Finite uniform-rank discretization is negligible, but RNG
  trajectories differ from the previous multinomial implementation. Local
  generators preserve within-device reproducibility for the new implementation.
  Metadata records negative_sampling_mode=batch_conditional_destination_with_replacement,
  exclude_negative_self_pairs=True, exclude_negative_original_pairs=True and
  negative_empty_candidate_handling=positive_only. The configured rate is five
  slots per positive; effective counts exclude rows without candidates.
  Loss averages over positive edges plus valid negatives. Fixed-shape masks
  avoid boolean-indexing synchronization in training. The standalone
  sample_negative_edges helper returns only valid negatives. No global target
  sampler or separate target encoding is used. The legacy resample_negatives
  argument is accepted but negatives are always freshly drawn per batch.
- Add source headers and an identity marker to detect external packages that
  shadow this vendored package.
- Omit the upstream `py.typed` marker. Runtime type annotations remain, but the
  distribution does not declare this package as a PEP 561 typed package.

## Training throughput changes

- Features and positive/negative sampling follow the selected compute device.
  CUDA training gathers both positive endpoints directly from GPU features.
  The former `low_memory` argument and CPU-feature/GPU-training branch are removed
  from fit, fit_transform and internal training options.
- Keep a shuffled occurrence pool as CPU int64 edge IDs, and cache graph edges
  on the sampling device. Transfer only each round's index slice, then slice batches.
  The pool equals repeat_interleave(edge_ids, counts)[randperm(M)]; mapping a
  permutation of occurrence positions in chunks avoids a second full-size pool.
  This uses 8*M bytes of persistent host storage (about 1.56 GB for M=195 million).
  The initial shuffle is included in sampling_seconds. Unlike tf.data, there
  is no additional 10,000-element shuffle buffer or infinite repeated stream.
  Generate conditional negative draws with a separate local Torch generator on CUDA.
  NegativeSamplingBuffers prepares relative source/destination rows, candidate-validity masks,
  BCE weights and valid-example counts in the round sampling phase. Labels and
  source rows are shared by batch size; per-position destination rows, weights,
  masks and counts are reused across rounds (tail sizes have separate entries).
  Training gathers directly
  from source/destination embeddings, avoiding repeated embedding tensors and
  batch-level mask/weight/denominator construction. RNG draws and loss definition
  are as documented above; indexed gradient accumulation can differ in floating rounding.
  Buffers are overwritten only after all backward passes in a round finish.
  CPU/MPS fallbacks remain available; repeated endpoint arrays are not built.
- Merge endpoint forward passes when BatchNorm and Dropout are disabled, as in
  the GeoTrinity adapter. Retain separate forwards when either option is enabled.
- Encode every endpoint occurrence in its original batch order; repeated node
  IDs are not compacted. The deduplicate_endpoints parameter, ID/inverse mapping
  workspaces and encoding-mode metadata have been removed. New checkpoints omit
  the parameter; legacy fields are ignored when loading. Embeddings are
  recomputed after each optimizer update.

## Optimizer alignment and stage timing

Per-epoch history records avg_positive_loss (positive BCE sum / positive count),
avg_negative_loss (valid negative BCE sum / valid negative count, zero if none),
valid_negative_samples, negative_proposals (configured slots) and valid_negative_ratio.
It also records positive_samples_without_negative_candidates,
no_negative_candidate_ratio, and unique_negative_pairs_per_batch_mean. Distinct
pair counting is optional and disabled by default: set native
`negative_diagnostics=True` to
measure it. Otherwise unique_negative_pairs_per_batch_mean is None, not zero.
Enabled counts use sample IDs within each batch and are averaged over batches;
this is not a count of unique pairs over the entire epoch. The option does not
consume RNG draws or change training results. Other sample/loss counts remain
available in either mode. Native save/load preserves the diagnostic option. These two
conditional mean losses do not add up to the total. The separately recorded
positive_loss_contribution and negative_loss_contribution use each batch's
valid-example denominator and the same positive-count epoch weighting as
avg_latent_loss; adding correlation_loss_contribution reproduces that total
within rounding. Diagnostics accumulate detached tensors and use one host
transfer per round. Training remains unclipped and the loss definition is
unchanged. The comparison script exports all history fields in CSV and adds
parametric_loss_components.png for component means, contributions and ratios.

New MLPs retain the native nn.Linear initialization for every hidden and output
layer: Kaiming uniform with a=sqrt(5) for weights and uniform bias within
[-1/sqrt(fan_in), 1/sqrt(fan_in)]. The experimental Xavier-uniform/zero-bias
override was removed for an initialization-only comparison. Metadata identifies
new fits as torch_linear_default. Loading a checkpoint restores its original
weights and recorded initialization, including earlier Xavier checkpoints.
Native and adapter checkpoints and MNIST comparison timing records (including
epoch 200) store experiment_metadata: sampling mode, initialization, actual
network configuration, seed, package version, upstream commit and a SHA-256
fingerprint of the named local package source files. This fingerprint identifies
uncommitted package changes without relying on a clean Git tree. It does not
cover the comparison runner or the rest of GeoTrinity. Old checkpoints lacking
metadata remain readable; their initialization is unknown_legacy on refit.

Native correlation_weight now defaults to zero, matching the disabled auxiliary
loss in the GeoTrinity adapter. An integer fit random_state seeds initialization,
dropout and edge sampling. CPU and selected accelerator RNG states are restored
after fit (including exceptions); None leaves them unseeded. Existing networks
are retained on repeated fit calls. Reproducibility is within a device/backend,
not a guarantee of bitwise agreement across devices.

Training now uses Adam with explicit weight_decay=0, retaining the configured
learning rate. Gradient clipping is disabled for comparison experiments; this
differs from official Parametric UMAP's clipvalue=4. The adapter uses
ReLU for new fits. Activation is recorded in adapter checkpoints; checkpoints
without this field restore GELU (the previous adapter behavior). Network widths
and tensor state keys are unchanged.

CUDA uses fused Adam; CPU/MPS use non-fused Adam. All floating optimizer
states, including step counters, are explicitly initialized as FP32 regardless
of the process default dtype. Before each update, foreach infinity norms of
gradients and the detached loss are checked for finite values in FP32. This
avoids AMP helper kernels and keeps one host decision per batch. No compiled
path or mixed precision is enabled. The optimizer and finite-check path are
recorded in experiment_metadata.

Backend stage_timings records exact kNN, scales/weights, sampler setup, all
positive/negative sampling, training loop, callbacks and residual setup.
With native `detailed_timing=True`, graph
and round phase boundaries synchronize CUDA for stage attribution. Default
`detailed_timing=False` removes these barriers: stage durations reflect host
execution and existing waits rather than isolated GPU kernel time. Graph work
is then reported jointly as graph_seconds, with knn/scales subfields left at zero.
Total backend_fit_seconds still synchronizes at fit completion. The per-batch
finite-loss/gradient check remains before every optimizer update in both modes.
History and callbacks still run every round. A single shared epoch progress bar
updates completed counts, loss and current LR, using the same shared format as diffusion,
Transformer and parametric Sammon bars (elapsed/estimated total time). Detailed positive/
negative losses and LR remain in history. Batch bars and duplicate per-epoch print lines are removed; the bar
closes on success or exceptions. Sampling precomputes one round's
indices, validity masks, weights and valid counts, using bounded
O(round_positive_draws) storage. This moves mask/count preparation from
training_loop_seconds into sampling_seconds; compare total fit time rather than
only the training stage when assessing speed. Diagnostics expose
outer fit, backend fit and curve fit separately to avoid adding nested totals.
The comparison runner fits standard UMAP once and defaults to parametric batch
variants 512/1024 on identical data and 500-round budgets.

## GeoTrinity adapter

The integration adapter lives beside the native estimator in
`parametric_umap.py`. Internal callers import
`geotrinity.parametric_umap.parametric_umap`; no compatibility alias or package-level
adapter export is added. Tensor-state checkpoint fields and legacy inference
behavior are retained. The local source fingerprint covers the combined module.

GeoTrinity's parametric_hidden_dims=None resolves to two equal hidden widths
(max(32, D), max(32, D)), where D is the actual latent input dimension,
for all parametric layouts.
Explicit two/three-layer tuples remain supported, including unequal widths.
Three equal layers can be selected with (W, W, W). Existing GeoTrinity checkpoints
are restored with their saved widths made explicit in the fitted layout
configuration. Native estimator defaults and explicit MNIST widths are unaffected.

`geotrinity.parametric_umap.parametric_umap.VendoredParametricUMAP` resolves the existing
`umap_n_neighbors`/`umap_min_dist` configuration. It obtains a/b using the local
`parametric_umap.model.find_ab_params(spread=1, min_dist=...)`. New fits pass raw
float32 features to both graph construction and the MLP, without centering or
RMS scaling. Every fit resets `input_mean` to zero and `input_scale` to one,
including refits of older models. These checkpoint fields remain for compatibility:
loading an older checkpoint still applies its saved mean and scale at inference.
The GeoTrinity adapter disables the
upstream optional correlation term (`correlation_weight=0`) and batchnorm /
Dropout, uses ReLU for new fits, and shares the existing `parametric_hidden_dims` and
`parametric_lr` settings.

## Alignment baseline and remaining differences

Sampling/graph semantics follow umap-learn 0.5.12:
https://github.com/lmcinnes/umap/blob/release-0.5.12/umap/parametric_umap.py
https://github.com/lmcinnes/umap/blob/release-0.5.12/umap/umap_.py
The graph/curve kernels are local Torch ports, as documented above.

UMAP `layout_epochs` (H) remains the actual number of training rounds, default 500.
Let G be explicit graph_epochs, or H when it is None.
Use G for weak-edge pruning and integer repeats r_e = floor(G * weight_e).
In the default pool mode, the total positive draw budget M = sum(r_e) is divided across H rounds using
integer quotient and remainder, so round sizes differ by at most one and sum
exactly to M. There is no per-round sample cap. A shuffled CPU occurrence pool
stores one edge index per occurrence rather than two expanded endpoint arrays.
Graphs with M < H are rejected rather than logging empty training rounds.
Each positive has five negative slots; anchors with no valid batch candidates contribute no negatives. The H slices traverse the pool without
replacement: every edge occurs exactly floor(G * weight) times in the full pass.
Epoch zero creates a new shuffle; nonzero round requests reuse its slices.
The official extra buffered shuffle and infinite repeat are not reproduced;
we retain H reporting rounds and consume the entire finite budget once.
With positive batch size B and BatchNorm disabled, updates are
sum(ceil(round_draws/B)). When BatchNorm is enabled, a one-edge tail and the
preceding full batch are rebalanced as [B-1, 2] for B >= 3. For B = 2 they
are merged into one batch of three; budget step counts reflect this merge.
All positive draws and separate endpoint forwards are retained.
Rounds with fewer than two positive edges are rejected before optimizer setup
when BatchNorm is enabled. We keep partial batches and H reporting rounds, so
update counts can exceed an official traversal
with dropped remainders even though total positive draws match the repeat budget.
Graph size, total draws, per-round draw/update ranges and total updates are logged
and saved in adapter metadata. Per-round history includes actual draws and steps;
loss averages are weighted by batch sample count. Other layout budgets are unchanged.
Large-data approximate neighbor search is also not reproduced: kNN remains exact.
It uses torch.cdist on the configured training device (CUDA when selected),
with independent query/reference blocks and top-k merging. Native
knn_query_block_size defaults to 1024; knn_ref_block_size=None follows the query
size, preserving the former 1024-by-1024 default. The GeoTrinity adapter uses
these backend defaults.
No full N-by-N distance matrix is allocated. Direct Euclidean computation avoids
matrix-product cancellation near duplicate points. Input features reside on the
selected device; neighbors/distances are transferred to CPU for graph weights.
Distance workspace scales with query_block_size * ref_block_size plus
query_block_size * k,
with O(N*k) neighbor outputs and O(N*D) device input storage. Search still costs
O(N squared * D); GPU acceleration does not make it approximate.
These choices avoid materializing a graph_epochs-times-expanded edge list.

The standard q curve and automatic architecture remain local choices; the official 0.5.12
log-probability/log-sigmoid loss chain is not reproduced. This is not a claim of
numerically identical training to official Parametric UMAP. Existing checkpoints
still load, but newly trained coordinates will differ from the former sampler.

All fitted network weights, curve metadata and preprocessing parameters are stored inside
GeoTrinity's `geotrinity.pt`. No Keras files or training reference bank are needed for
projection. Ordinary non-parametric UMAP still uses umap-learn.


## Bounded runtime caches

Native `sampling_group_size=8`, `cache_graph=True` and
`detailed_timing=False` are backend options, validated and preserved in native
checkpoints. The GeoTrinity adapter uses their defaults.
Old checkpoints use these defaults on a later refit; inference weights and
preprocessing are unaffected. The sampler uses the same within-batch conditional
candidate distribution, but grouped RNG calls can change seeded trajectories.

Positive sampling uses per-round schedules and has no global pool or pool cache.

Fuzzy graphs are reused across native instances and GeoTrinity adapter fits in a
process-local LRU bounded to 256 MiB (including CPU feature snapshots and sparse
graph arrays) and eight entries. Input shape, dtype, neighbor count, device and
builder identity must match, followed by an exact torch.equal content check.
Thus changed input values, even in the same tensor object, invalidate reuse.
Graphs are copied on insertion and cache hits to isolate caller mutations.
Oversized inputs/graphs bypass storage. `cache_graph=False` disables lookup and
insertion; `from geotrinity.parametric_umap import clear_graph_cache` releases all
entries. Cache state is not serialized. Metadata records graph_cache_hit.


## Independent positive-edge budget and training rounds

Native `graph_epochs: int | None = None` separates sampling budget G from
training/reporting round count H (`n_epochs`). The GeoTrinity adapter uses
layout_epochs for both budgets. Native validation rejects nonpositive integers, booleans and nonintegers. None resolves to H
on each fit, preserving the previous default sampling, RNG order and training.

An explicit G controls pruning below max_weight/G and the finite occurrence pool
with r_e=floor(G*weight_e). H only partitions that pool with integer quotient and
remainder. The pool is consumed once, not once per reporting round. At fixed G,
raising H does not multiply the number of positive draws; additional per-round
tails can increase update counts. Partial batches remain included. Every round
must receive at least one positive draw, or two with BatchNorm; inadequate budgets
fail before optimizer creation. Raising G can change both the sampled edge set
and the training amount. No repeated-pass parameter is introduced.

Training budget records resolved graph_epochs and epochs separately, and experiment
metadata also retains the configured value (including None). Native save/load
preserves graph_epochs; missing fields in older checkpoints restore None. Adapter
checkpoints retain the resolved budget in training_budget. The cached fuzzy graph
is built before epoch-dependent pruning, so graph caching intentionally remains
independent of G and H. G does not change precision or the kNN/graph kernels.


## Scheduled positive edges and asymmetric kNN blocks

Positive sampling always uses fixed seeded integer phases phi_e in [0,H).
For edge e with repeat count r_e, round t activates
floor(((t+1)*r_e + phi_e)/H) - floor((t*r_e + phi_e)/H) occurrences.

The implementation splits r_e into quotient/remainder against H and uses integer
accumulators, avoiding floating-point interval drift. Counts sum exactly to r_e
for every edge, including r_e > H where an edge appears multiple times in a round.
Only each round's occurrences are expanded and shuffled; no global M-length pool
or CUDA index-pool cache is allocated. Phases are fixed for the sampler instance;
arbitrary round access computes counts directly. A new fit creates new phases,
reproducible from seed+2 (None uses a local unseeded generator). Round shuffles
still use the existing positive generator.

State is O(E+H), and working memory is O(E + max_round_draws), rather than O(M).
Planning scans E edges over H rounds, costing O(E*H), and generation scans E edges
per round. There is no guaranteed H-fold reduction in total memory or improvement
in speed. Scheduled rounds need not have balanced sizes or the pool's temporal
random distribution. Exact planned round counts are audited before optimizer
creation; empty rounds, or single-edge rounds under BatchNorm, reject the fit.
Increase graph_epochs or reduce n_epochs if this occurs.
The positive budget, retained tails, conditional-negative rules and precision
remain unchanged, but minibatches, gradients and learned coordinates may differ.

`exact_knn`, `compute_knn_scales` and `build_fuzzy_graph` accept independent
query_block_size and ref_block_size. Existing block_size calls remain supported.
Query/reference settings propagate from the estimator/adapter and are part of
graph cache identity, since tied-neighbor choices can depend on block partition.
Direct FP32 cdist with donot_use_mm_for_euclid_dist remains in force; no AMP, TF32
setting or approximate search is introduced. Larger reference blocks reduce merge
calls at increased O(query*reference) workspace; benchmark before selecting 4096
or 8192. Metadata records effective knn_blocks and positive_sampling. Native
checkpoints preserve kNN options; old checkpoints use query=1024,
reference=None when absent. Obsolete positive_sampling and index_cache_mb fields
are ignored on load. Inference weights are unchanged; later fits use schedules.

### Boundary validation and correlation stability

Correlation standard deviations clamp variance before taking its square root,
preserving the 1e-8 standard-deviation floor while avoiding NaN gradients for
constant distances and singleton batches. Zero-distance vector norms are unchanged.
Refits retaining an existing network reject mismatched input dimensions before
metadata collection and graph construction. The adapter validates nonempty,
positive integer hidden widths at construction; legacy GELU checkpoint defaults
remain unchanged.

History adds avg_bce_loss: the sum of positive and valid negative BCE terms divided
by their total count across the round. It excludes the correlation penalty.
avg_latent_loss retains its positive-edge-weighted batch-loss definition and
continues to include any correlation penalty. Training gradients are unchanged
outside the correlation stability fix.

### Sampling masks and round statistics

Every round prepares all negative batches before training begins. Outputs
remain independent and are reused only after that round's backwards finish.
The temporary group-at-a-time training change was reverted; preparation still
uses groups to amortize sampling kernels while keeping batch pools independent.

Each positive edge stores one boolean candidate-availability mask, broadcast over
its negative draws. The persistent FP32 BCE weight buffer is removed. Positive
and masked negative losses are each reduced once. Seven raw statistics per batch
are stored in a preallocated round tensor and their weighting/aggregation happens
at round end. Existing history definitions remain intact, with possible last-bit
differences from reduction order. Finite-gradient checks still run before every
optimizer update. No compilation or precision changes are introduced.

Scheduled sampling caches phase/base/remainder tensors and reusable count scratch
on the requested device, generating only this round's IDs there. Explicit output
sizes avoid a device-to-host count query. Switching devices refreshes the cache;
pool remains the default. CUDA exact kNN retains its O(N*k) result tensors on GPU
and transfers them after all query blocks finish when the estimated output size
fits within a quarter of free memory. Insufficient memory or output allocation
failure retains the original per-query CPU output path. Distance arithmetic and
top-k selection order are unchanged.

The MNIST comparison script exposes `--positive-sampling`, `--sampling-group-size`,
`--knn-query-block-size` and `--knn-ref-block-size` with estimator defaults.

### Selectable batch negative distributions

Native `negative_sampling` selects conditional_unique or batch_permutation.
The MNIST script fixes conditional_unique, and the GeoTrinity adapter uses the backend default.
The default `conditional_unique` samples uniformly with replacement over distinct
batch destination IDs after excluding the positive source and destination. It
sorts/compacts each batch separately into fixed-width padded arrays and uses the
same forbidden-interval sampling logic; no CUDA ragged-output length query is
needed. It changes the negative distribution, not the positive graph sampling,
and does not imply global-node uniformity or fix empty candidate pools.

`batch_permutation` matches official Parametric UMAP's pairing construction:
repeat each source and destination row negative_sample_rate times and independently
permute the repeated destination row list within each batch. Every destination
occurrence appears exactly negative_sample_rate times. Self-pairs and original
positive pairs are retained and all proposals are valid, including singleton
tails. This mode avoids conditional sorting/search and float32 rank draws; it
does not deduplicate destinations. It changes pairing only, not the local loss
formula, optimizer, precision or other official/local implementation differences.

Every round prepares all negative outputs before the first batch forward; no
group-at-a-time training or asynchronous producer is enabled. Output buffers are
independent across batches and reused after the round ends. Both conditional
modes store one candidate-validity bit per positive edge and mask all its draws
if no candidate exists. Permutation mode retains every draw. Experiment metadata
records the actual distribution, exclusions and sampler. Native checkpoints save
the mode; missing fields in older checkpoints restore conditional_unique.
The removed occurrence-weighted mode is migrated to conditional_unique on native
load for subsequent refits. Stored weights and historical training metadata are
preserved, so inference is unaffected. No occurrence-weighted sampling branch
remains in the sampler or its public options.
Adapter checkpoints retain the experiment metadata; a subsequent adapter fit
uses the backend default.

Running `python tests/mnist_umap_comparison.py` uses only conditional_unique at
batch size 512; there is no negative-sampling CLI switch. Explicit
`--batch-size`/`--batch-sizes` settings compare batch variants of this sampler.
All timed fits start with a cold local graph cache. Mode names appear in output
filenames, snapshot directories, comparison plots and metrics CSV rows.

### GeoTrinity configuration surface

DefaultConfig and TimeSeriesConfig expose only parametric_latent_layout,
parametric_hidden_dims and parametric_lr. The adapter uses layout_epochs,
batch_size and the backend defaults for its other settings. Advanced options
remain available directly on ParametricUMAP and in the MNIST comparison script.

### Unique compaction, cache lifetime and early validation

Unique destination compaction sorts destination IDs once, computes unique-group
indices with a prefix sum, and scatters each group's first sorted position into
its compact prefix. Non-start occurrences write to separate per-occurrence tail
slots, making scatter destinations collision-free. This preserves the original
representative rows, including their dropout embeddings. Persistent scratch
replaces temporary compaction allocations; group scratch estimates include these
extra buffers. No floating-point precision or sampling distribution changes.

At the end of prepare(), output caches retain only group keys and batch sizes
used by the current round. Unused old tail shapes are evicted, while every current
round output remains independent and alive through backward. There is still one
complete preparation phase before training, with no asynchronous prefetch.

Native fit rejects noninteger/bool component counts, neighbor counts, epoch counts
and batch sizes, zero-width features, and non-real/nonfinite correlation weights
before network initialization, source metadata collection and graph construction.
Finite real correlation weights keep their existing sign semantics.

### Explicit MNIST graph budget and retained tails

The MNIST script exposes --graph-epochs with an independent default of 500;
--epochs controls training/reporting rounds. Warmup uses both budgets of 10.
Scheduled sampling preserves integer repeats across all rounds;
metadata records positive_passes=1 and within-round shuffling.

Partial batches are always retained, including BatchNorm's singleton guard.
There is no selectable tail policy or tiny-tail balancing mode. New checkpoints
omit the former policy field; loading older checkpoints ignores that field.
The MNIST script compares batch sizes using the same retained-tail behavior.
The additional batch-size/tail diagnostics and runtime loss validator were removed.

### Uniform FP32 and protected model state

All floating tensors in the Parametric UMAP backend now use explicit FP32:
features, MLP parameters and BatchNorm buffers, curve fitting, kNN distances,
smooth scales, graph weights, sampling uniforms, loss/statistics and Adam states.
Index/count schedules and masks retain integer/bool storage. Process-global
Torch dtype is not modified. Native and adapter outputs, including empty
outputs, are FP32. The MNIST script uses FP32 preprocessing and snapshot inputs.
This replaces the former FP64 curve/search/rank intermediates; seeded draws and
training trajectories need not match historical runs. Existing tensor checkpoints
are converted to FP32 on load, with finite-value checks after conversion.

Native callbacks restore the prior training mode even on exceptions. Native
transform restores mode and rejects non-finite projection coordinates. Native
load rejects non-finite parameters and buffers before marking a model fitted.
Adapter refits build and validate a replacement model, including projection,
before committing normalization, network, curve, history and diagnostic state.
Validation, training, callback or projection failures leave the prior model intact.

### Minimal runtime validation

Validation stays at external input, graph/sampling entry points and checkpoint
loading. The training budget rejects empty rounds before optimization; the loop
therefore no longer repeats the zero-batch check. Successful backend training
also makes an adapter-wide history rescan unnecessary. Fixed MLP output shapes
are guaranteed by construction and strict state loading, while projection
finite-value checks remain. Parameter lower bounds are checked once in the
input-validation loop, and membership kernels reuse the existing neighbor mask.
Negative-sampling metadata describes an already validated mode. Runtime source
identity assertions were removed; source provenance is still recorded in
metadata. The unused estimator loss object was removed because training uses
the functional masked loss. Loss/gradient checks before updates, BatchNorm tail
guards, mode restoration and transactional adapter refits remain in place.
The provenance test no longer reads the intentionally removed LICENSE file.

### Fixed int32 positive pools and shared sampling plans

Positive occurrence pools always use int32 storage. Pool sizes outside the signed
int32 range reject before occurrence allocation; reduce graph_epochs or select
scheduled sampling, which has no global occurrence pool. There is no dtype
selector or int64 fallback. Node IDs, repeat counts and schedules retain their
integer types; float computations remain FP32. Older checkpoint dtype selectors
are ignored on load, and new checkpoints contain no such setting.

prepare_positive_plan(X, random_state=...) builds the graph and freezes one pass.
This read-only plan is bound to a CPU feature snapshot, neighbor count, graph
budget, reporting rounds and sampling mode. fit(..., positive_plan=plan) shares
immutable pool data with independent device caches, without conversion or
reshuffling. Scheduled plans share phases and use the fit seed for round
permutations. Negative sampling still uses the fit's local seed. No plan is
required for inference.

MNIST uses fixed int32 pools and defaults to tail policy retain. Dtype comparison
arguments, loops and comparison-only reports have been removed. Batch/tail
variants can still share one plan per repeat. Graph, shuffle and canonical-hash
costs are recorded once in positive_plan.json, outside per-fit times. The optional
standard-UMAP timing ratio accounts for that shared preparation. Pool bytes and
plan hashes remain recorded. Round partitioning, retained tails, fixed positive
budget and negative candidate rules are unchanged.

### Input-state preservation and optional source hashes

Native fits validate inputs, feature dimensionality and any shared positive plan
before replacing fitted history, budget, timing or experiment metadata. Rejected
inputs leave the prior fitted state intact. Adapter construction passes min_dist
alongside the explicitly fitted a/b curve parameters, so native configuration and
saved settings describe the actual curve. Source SHA-256 remains available when
all six Python sources can be read; an OSError while reading sources records
source_sha256=None without blocking fit, inference or checkpoint loading. Package
version and upstream commit remain recorded. This permits source-free or
read-restricted deployments without presenting a partial digest as a full hash.

### Compact validity scratch and canonical cache keys

Conditional negative-sampling workspaces return a (groups, batch, 1) view of
has_candidates instead of allocating/copying a repeated rate-wide validity
tensor. Permutation workspaces likewise keep one true bit per positive edge.
Training output masks remain independently owned per batch; public flat negative
sampling helpers expand validity only when returning one flag per proposal.
The random draw shapes, destination selection and batch loss are unchanged.

Sampling metadata is assembled once from the estimator's requested modes.
negative_sampling_metadata owns negative mode descriptions. Negative sample
rates default directly to 5; budgets and proposal metrics use the configured rate.
There is no subsequent replacement of hard-coded conditional/pool descriptions.

Fuzzy graph cache keys and builder arguments use effective block sizes: omitted
query size means 1024 and omitted reference size follows the query. CUDA aliases
resolve to the current explicit device index; CPU aliases resolve to cpu.
Equivalent settings share entries, while different GPU indices and different
effective block sizes remain distinct. Cached feature equality and graph copy
isolation are preserved.

### Scheduled sampling only

The positive_sampling and index_cache_mb estimator parameters, global occurrence
pool, CUDA pool cache and pool byte statistics have been removed. EdgeSampler
always expands and shuffles only the active round. The MNIST script has no
sampling selector and identifies results as scheduled. Earlier pool-specific
implementation notes above describe historical behavior, not selectable options.


### Device-resident Torch sparse graph (2026-11-10)

This supersedes earlier CPU/SciPy graph and memory-dependent kNN output notes.
Automatic device selection now uses CUDA when available, otherwise CPU. Explicit
CPU/CUDA selection remains supported. kNN outputs, smooth-kNN scales, membership
weights, fuzzy union, graph-cache snapshots and sampling schedules stay on the
selected device. There is no free-memory query or allocation-failure CPU fallback.
Fuzzy union uses coalesced Torch COO edges and reverse-edge lookup, implementing
P + P.T - P*P.T without allocating a dense N-by-N graph. Zero entries are removed.
Curve fitting also follows the selected device and its cache is device-specific.

The EdgeSampler accepts legacy externally supplied SciPy graphs through a
conversion boundary; normal graph construction and training make no direct SciPy calls.
Scalar counts may be read by Python for batch scheduling; exported coordinates,
checkpoint tensors and reproducibility hashes retain their CPU interfaces.
GPU graph caches remain bounded by the existing 256 MiB/8-entry policy and can
be released with clear_graph_cache(). No optimizer, loss or edge budget changes.


### Projection output devices

Native transform/fit_transform and adapter fit/transform accept output_device,
which defaults to CPU for compatibility. Nonempty and empty outputs follow that
choice. Network evaluation still runs on the configured compute device. GeoTrinity
requests its model device for parametric UMAP training and test coordinates,
avoiding the former GPU-to-CPU-to-GPU round trip.

### Device-side rejection of non-finite updates

CUDA fused Adam receives a reusable device-side `found_inf` scalar derived from
the loss and gradient finite checks. An invalid batch skips parameters, Adam
moments and step counters together, without converting the scalar to a Python
boolean. Skipped updates are counted on-device and transferred with the existing
epoch summary. A nonzero count raises `FloatingPointError` before history or
callbacks publish that epoch. Valid batches in the same epoch still update the
network; the epoch is not rolled back. CPU non-fused Adam skips invalid updates
using a local boolean and reports them at the same epoch boundary. No loss
scaling, mixed precision or gradient clipping is introduced.

### Endpoint indices and reusable input storage

Round preparation builds source-then-destination indices before the optimizer
loop. Each batch gathers features into a reusable input buffer and performs one
merged MLP forward when BatchNorm and Dropout are both disabled. Otherwise the
original separate forwards are retained. Input buffers are overwritten only
after backward finishes. No embeddings are cached across optimizer steps.

The experimental batch-local deduplication was removed after the MNIST 200-round
comparison slowed from 113.45 s to 120.15 s. Full endpoint batches avoid its
sorting, inverse-index gathers and gradient accumulation overhead, with no
unique-count transfer during round preparation.

The GeoTrinity adapter passes `8 * cfg.batch_size` as the positive-edge training
batch size to the native estimator. Transformer and other layout batches retain
their configured size; projection inference still uses `cfg.eval_batch_size`.
Epoch and positive-edge occurrence budgets are unchanged.
