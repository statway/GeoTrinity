from dataclasses import dataclass, replace as dataclass_replace
from typing import Any


def validate_pipeline_stages(config, *, encoder_available=False):
    """Validate selected training stages before performing expensive work."""
    if not (config.use_diffusion_layout or config.use_transformer_train or config.use_latent_layout):
        raise RuntimeError("At least one layout/train stage must be enabled.")
    if config.use_latent_layout and not (config.use_transformer_train or encoder_available):
        raise RuntimeError(
            "use_latent_layout=True requires use_transformer_train=True or an existing fitted encoder."
        )


@dataclass(frozen=True)
class DefaultConfig:
    # ── Runtime & Output ──────────────────────────────────────────────────────
    device: str = "auto"  # "auto" prefers CUDA.
    output_dir: str = "results"
    # 0: silent; 1: stage summaries; 2: + optimizer/init details & plots; >=3: + calibration details & CSV.
    verbose: int = 3
    seed: int | None = 123

    # ── Stage 1: Diffusion Manifold Prior ─────────────────────────────────────
    # Full-sample mode (landmarks=None) only: "gauss", "cknn", "box", "umap", "phate".
    # Landmark mode always uses bipartite_landmark_kernel.
    kernel_type: str = "gauss"
    # Optional degree/hubness normalization exponent for full-sample gauss/cknn/box kernels (0.0: none, 1.0: degree-normalized; unused in landmark mode).
    kernel_alpha: float = 0.0
    kernel_delta: float = 1.0
    # Super-Gaussian decay exponent gamma > 0 for gauss_kernel and bipartite_landmark_kernel (1.0: standard Gaussian, 2.0: quartic).
    kernel_gamma: float = 1.0
    # Pairwise distance on diffusion distributions: "bhattacharyya" (default, sqrt(-2 log G)), "fisher_rao" (2 arccos G), or "hellinger" (sqrt(2(1 - G))).
    diffusion_metric: str = "bhattacharyya"

    # Optional linear PCA prior to diffusion-graph construction (encoder/decoder stay in original space):
    # - None: disabled;
    # - int >= 1: fixed component cap;
    # - float in (0, 1]: target cumulative explained variance ratio;
    # - (max_components, target_energy): component cap with variance target.
    graph_pca: int | float | tuple[int, float] | None = None

    # Diffusion time specification:
    # - "auto": multiscale Haar integral over [1, t*] using spectral-dimension peak t* in [1, 200] (falls back to t=1 if t* == 1; default);
    # - positive float/int (or (t1, t2) with t1 == t2): fixed single-scale exp(-t * L_rw);
    # - (t1, t2) with 0 < t1 < t2: scale-invariant log-time (Haar) heat integral over [t1, t2].
    t: float | str | tuple[float, float] = "auto"

    # Optional landmark subsampling for large datasets:
    # - None: full-sample mode (all samples);
    # - int >= 1 (e.g. 3000): landmark count using default "kmeans";
    # - (method, count): explicit selector ("kmeans", "mbk", "kcentroid", "dams", "pps") and count.
    landmarks: int | tuple[str, int] | None = None
    # Sample-graph neighbors (including self) when landmarks=None,
    # or nearest landmarks per sample when landmarks is set.
    neighbor_k: int = 10

    # ── Batching & Pipeline Stages ────────────────────────────────────────────
    # eval_batch_size=None reuses batch_size;
    # samples_per_group=None shuffles uniformly, positive int enables grouped neighborhood sampling.
    batch_size: int = 1024
    eval_batch_size: int | None = None
    samples_per_group: int | None = None

    # Stages enabled by train(); explicit fit/train methods run when called.
    # Disabling diffusion layouts does not disable the graph needed for training.
    use_diffusion_layout: bool = True
    use_transformer_train: bool = True
    use_latent_layout: bool = True

    # ── Stage 2: Autoencoder Architecture & Training ──────────────────────────
    transformer_epochs: int = 300
    emb_dim: int = 128
    num_heads: int = 4
    # None defaults to 2 * emb_dim.
    mlp_dim: int | None = None
    num_layers: int = 2
    attention_dropout_rate: float = 0.0
    # "transformer" or "mlp".
    decoder_type: str = "transformer"
    # Optional spatial patch size (int or (patch_h, patch_w)) for 2D/3D image inputs;
    # None uses an adaptive grid of up to 4x4 patches (exact 4x4 when divisible by 4).
    image_patch_size: int | tuple[int, int] | None = None
    transformer_lr: float = 3e-4
    # Dimensionless variance-normalized MDS structure and NMSE reconstruction weights.
    structure_weight: float = 1.0
    recon_weight: float = 1.0

    # ── Stage 3: Low-Dimensional Visualization & Layout ───────────────────────
    # Plotting supports 2 or 3 dimensions.
    vis_dim: int = 2
    # "lmds", "mds", "sammon", "mcgee", "logstress", "ce", "umap" (optional: trinity[umap]).
    # A nonempty tuple/list runs unique methods in separate subdirectories.
    vis_method: str | tuple[str, ...] | list[str] =  "lmds" # ("lmds","umap")
    # Hinge repulsion weight for "lmds" non-neighbor pairs; ignored by other layout methods.
    lmds_tau: float = 10.0
    layout_epochs: int = 300  # 0: initialization only, except UMAP.
    # Initial non-UMAP layout LR; cosine-decays to 1% over layout_epochs with per-epoch Adam steps.
    layout_lr: float = 0.1

    # Learn pointwise Pre-LN residual MLP latent projections; diffusion layouts are unaffected.
    parametric_latent_layout: bool = True
    # None: (max(32, D), max(32, D)), D=actual latent input dimension.
    # Explicit tuples choose 2 or 3 residual block widths, e.g. (100, 50) or (100, 50, 25).
    parametric_hidden_dims: tuple[int, ...] | None = None
    parametric_lr: float = 3e-3

    umap_n_neighbors: int | None = None
    umap_min_dist: float = 0.1
    # Neighbors for non-parametric test-to-training layout interpolation; unused by UMAP/parametric.
    test_projection_k: int = 15
    cmap: str = "auto"
    # Layout epoch snapshot interval (when verbose >= 2); 0 or None disables snapshots (including epoch 0).
    layout_snapshot_every: int | None = 100

    @property
    def resolved_eval_batch_size(self) -> int:
        return self.batch_size if self.eval_batch_size is None else self.eval_batch_size

    @property
    def resolved_mlp_dim(self) -> int:
        return 2 * self.emb_dim if self.mlp_dim is None else self.mlp_dim

    def replace(self, **kwargs: Any) -> "DefaultConfig":
        return dataclass_replace(self, **kwargs)


@dataclass(frozen=True)
class TimeSeriesConfig(DefaultConfig):
    """Extend ``DefaultConfig`` with time-series delay-window settings."""

    # Linear PCA on flattened delay windows prior to graph construction.
    graph_pca: int | float | tuple[int, float] | None = (200, 1 - 1e-5)

    # Delay coordinates per newest-to-oldest window [x_t, x_{t-tau}, ...].
    time_steps: int = 3
    # Time points per encoder/Transformer-decoder token.
    time_patch_size: int = 1
    # Delay spacing; span=(time_steps-1)*tau+1.
    tau: int = 1
    stride: int = 1  # Step between window starts within each trial.
    # Append a trailing window; interior gaps may remain.
    ensure_full_coverage: bool = False
    # Labels use the earlier center bin; "time" colors by center time,
    # "input" selects supplied labels at that center (or one label per trial).
    color_by: str = "input"
    umap_min_dist: float = 0.3
