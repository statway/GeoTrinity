# Vendored from https://github.com/fcarli/parametric_umap/tree/main/parametric_umap
# Upstream commit: 8edcbe3e7bfea442ff9bf7ff39738943dc31e1c6
# Local adaptations are documented in UPSTREAM.md; BSD-3-Clause, see LICENSE.
"""Parametric UMAP implementation for dimensionality reduction using neural networks."""

from time import perf_counter
from hashlib import sha256

import torch

from .model import MLP, find_ab_params
from .edge_sampling import validate_negative_sampling
from .training import PositiveSamplingPlan, TrainingOptions, TrainingResult, implementation_metadata, synchronize, train


class ParametricUMAP:
    """A parametric implementation of UMAP (Uniform Manifold Approximation and Projection).

    This class implements a parametric version of UMAP that learns a neural network to perform
    dimensionality reduction. The model can transform new data points without having to recompute
    the entire embedding.

    Attributes:
        n_components (int): Number of dimensions in the output embedding
        hidden_dim (int): Dimension of hidden layers in the MLP
        n_layers (int): Number of hidden layers in the MLP
        n_neighbors (int): Number of neighbors to consider for each point
        min_dist (float): Effective minimum distance between embedded points
        spread (float): Effective scale of embedded points
        a (float): UMAP parameter controlling local connectivity
        b (float): UMAP parameter controlling the strength of repulsion between points
        correlation_weight (float): Weight of the correlation loss term
        learning_rate (float): Learning rate for the optimizer
        n_epochs (int): Number of training epochs
        batch_size (int): Batch size for training
        device (str or torch.device): Device to use for computations ('cpu' or 'cuda')
        use_batchnorm (bool): Whether to use batch normalization in the MLP
        use_dropout (bool): Whether to use dropout in the MLP
        compile_model (bool): Whether to apply ``torch.compile`` to the MLP
        model (Optional[MLP]): The neural network model (possibly compiled)
        is_fitted (bool): Whether the model has been fitted

    """

    def __init__(
        self,
        n_components: int = 2,
        hidden_dim: int = 256,
        n_layers: int = 2,
        n_neighbors: int = 15,
        min_dist: float = 0.1,
        spread: float = 1.0,
        a: float | None = None,
        b: float | None = None,
        correlation_weight: float = 0.1,
        learning_rate: float = 1e-3,
        n_epochs: int = 300,
        batch_size: int = 1024,
        device: str | torch.device | None = None,
        use_batchnorm: bool = False,
        use_dropout: bool = False,
        compile_model: bool = False,
        hidden_dims: tuple[int, ...] | None = None,
        activation: str = "relu",
        sampling_group_size: int = 8,
        cache_graph: bool = True,
        graph_epochs: int | None = None,
        knn_query_block_size: int = 1024,
        knn_ref_block_size: int | None = None,
        negative_sampling: str = 'conditional_unique',
        negative_sample_rate: int = 5,
        negative_diagnostics: bool = False,
        detailed_timing: bool = False,
    ) -> None:
        """Initialize ParametricUMAP.

        Parameters
        ----------
        n_components : int
            Number of dimensions in the output embedding
        hidden_dim : int
            Dimension of hidden layers in the MLP
        n_layers : int
            Number of hidden layers in the MLP
        n_neighbors : int
            Number of neighbors to consider for each point
        min_dist : float, optional (default=0.1)
            The effective minimum distance between embedded points
        spread : float, optional (default=1.0)
            The effective scale of embedded points
        a, b : float, optional
            UMAP curve parameters. If either is None, they are fitted from
            ``spread`` and ``min_dist`` via ``find_ab_params``.
        correlation_weight : float
            Weight of the correlation loss term
        learning_rate : float
            Learning rate for the optimizer
        n_epochs : int
            Number of training epochs
        batch_size : int
            Batch size for training
        device : str or torch.device, optional
            Device to use for computations ('cpu', 'cuda', or 'mps').
            Auto-detected if not specified (CUDA > MPS > CPU).
        use_batchnorm : bool
            Whether to use batch normalization in the MLP
        use_dropout : bool
            Whether to use dropout in the MLP
        compile_model : bool
            Whether to apply ``torch.compile`` to the MLP. Can yield
            10-30 % faster training on PyTorch 2.x at the cost of a
            one-time compilation delay on the first forward pass.
        negative_diagnostics : bool, optional (default=False)
            Count distinct negative pairs in every batch. Disabled by default
            to skip diagnostic sorting; the corresponding history field is None.
        sampling_group_size : int, optional (default=8)
            Prepare this many equal-sized batches together, retaining independent
            candidate pools. Sampling scratch is bounded to approximately 64 MiB
            except when one individual batch itself exceeds that size.
        detailed_timing : bool, optional (default=False)
            Synchronize CUDA at stage boundaries for accurate stage attribution.
            Otherwise stage durations measure host work and existing waits;
            total fit time still synchronizes once at completion.
        cache_graph : bool, optional (default=True)
            Reuse identical-input fuzzy graphs in a process-local 256 MiB cache
            with at most eight entries. Use clear_graph_cache() to release it.
        graph_epochs : int or None, optional (default=None)
            Positive-edge pruning/repeat budget. Explicit None uses n_epochs for backward
            compatibility. Integer repeats are scheduled across n_epochs rounds.
        knn_query_block_size : int, optional (default=1024)
            Query row block size for exact Euclidean kNN.
        knn_ref_block_size : int or None, optional (default=None)
            Independent reference row block size; None follows the query size.
        negative_sampling : str, optional (default='conditional_unique')
            Conditional unique sampling excludes each positive edge's
            endpoints. 'batch_permutation' shuffles repeated destination rows
            independently within each batch without those exclusions.
        negative_sample_rate : int, optional (default=5)
            Negative proposals per positive edge. Must be a positive integer.
            Proposals without valid candidates are masked in conditional sampling.

        """
        from .graph import resolve_device
        device = resolve_device(device)
        self.n_components = n_components
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.n_neighbors = n_neighbors
        self.min_dist = float(min_dist)
        self.spread = float(spread)
        if a is None or b is None:
            fitted_a, fitted_b = find_ab_params(self.spread, self.min_dist, device=device)
            self.a = fitted_a if a is None else float(a)
            self.b = fitted_b if b is None else float(b)
        else:
            self.a = float(a)
            self.b = float(b)
        self.correlation_weight = correlation_weight
        self.learning_rate = learning_rate
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.device = str(device)
        self.use_batchnorm = use_batchnorm
        self.use_dropout = use_dropout
        self.compile_model = compile_model
        self.hidden_dims = tuple(hidden_dims) if hidden_dims is not None else None
        if self.hidden_dims is not None:
            self.n_layers = len(self.hidden_dims)
        self.activation = activation
        if not isinstance(negative_diagnostics, bool):
            raise TypeError('negative_diagnostics must be a bool.')
        self.negative_diagnostics = negative_diagnostics
        for name, value, minimum in (('sampling_group_size', sampling_group_size, 1),):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f'{name} must be an integer >= {minimum}.')
        if not isinstance(detailed_timing, bool) or not isinstance(cache_graph, bool):
            raise TypeError('detailed_timing and cache_graph must be bools.')
        self.sampling_group_size = sampling_group_size
        self.detailed_timing = detailed_timing
        self.cache_graph = cache_graph
        if graph_epochs is not None and (isinstance(graph_epochs, bool) or
                not isinstance(graph_epochs, int) or graph_epochs < 1):
            raise ValueError('graph_epochs must be None or a positive integer.')
        self.graph_epochs = graph_epochs
        for name, size in (('knn_query_block_size', knn_query_block_size),
                           ('knn_ref_block_size', knn_ref_block_size)):
            if size is not None and (isinstance(size, bool) or not isinstance(size, int) or size < 1):
                raise ValueError(f'{name} must be a positive integer or None for the reference block.')
        if knn_query_block_size is None:
            raise ValueError('knn_query_block_size must be a positive integer.')
        validate_negative_sampling(negative_sampling)
        self.negative_sampling = negative_sampling
        if isinstance(negative_sample_rate, bool) or not isinstance(negative_sample_rate, int) or negative_sample_rate < 1:
            raise ValueError('negative_sample_rate must be a positive integer.')
        self.negative_sample_rate = negative_sample_rate
        self.knn_query_block_size = knn_query_block_size
        self.knn_ref_block_size = knn_ref_block_size
        self.history = []
        self.training_budget = {}
        self.stage_timings = {}
        self.experiment_metadata = {}

        self.model = None
        self.is_fitted = False

    @property
    def network(self) -> MLP | None:
        """Read-only access to the MLP, unwrapping ``torch.compile`` if needed."""
        if self.model is None:
            return None
        return getattr(self.model, "_orig_mod", self.model)

    def _init_model(self, input_dim: int) -> None:
        """Initialize the MLP model.

        Parameters
        ----------
        input_dim : int
            The input dimension of the data

        """
        model = MLP(
            input_dim=input_dim,
            hidden_dim=self.hidden_dim,
            output_dim=self.n_components,
            num_layers=self.n_layers,
            use_batchnorm=self.use_batchnorm,
            use_dropout=self.use_dropout,
            hidden_dims=self.hidden_dims,
            activation=self.activation,
        ).to(self.device)
        self.model = torch.compile(model) if self.compile_model else model

    def _validate_training_input(self, values):
        values = torch.as_tensor(values, dtype=torch.float32).detach().contiguous()
        if (values.ndim != 2 or len(values) < 3 or values.shape[1] < 1 or
                not torch.isfinite(values).all()):
            raise ValueError('Parametric UMAP requires at least three finite samples and one feature.')
        for name, minimum in (('n_components', 1), ('n_neighbors', 2), ('n_epochs', 1), ('batch_size', 2)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f'{name} must be an integer >= {minimum}.')
        if self.n_neighbors >= len(values):
            raise ValueError('n_neighbors must be smaller than the sample count.')
        parameters = torch.tensor([self.a, self.b, self.learning_rate], dtype=torch.float32, device='cpu')
        if not torch.isfinite(parameters).all() or (parameters <= 0).any():
            raise ValueError('UMAP curve parameters and learning rate must be finite and positive.')
        try:
            if isinstance(self.correlation_weight, bool) or (isinstance(self.correlation_weight, torch.Tensor)
                    and (self.correlation_weight.dtype == torch.bool or self.correlation_weight.is_complex())):
                raise ValueError('Expected a real scalar correlation weight.')
            weight = torch.as_tensor(self.correlation_weight, dtype=torch.float32, device='cpu')
            if weight.ndim != 0:
                raise ValueError('Expected a real scalar correlation weight.')
            if not torch.isfinite(weight):
                raise ValueError('Expected a finite correlation weight.')
        except (TypeError, ValueError, RuntimeError, OverflowError) as error:
            raise ValueError('correlation_weight must be a finite real scalar.') from error
        return values

    def prepare_positive_plan(self, X, *, random_state=0):
        """Build a shared graph/pass outside fit timers for controlled comparisons.

        Treat the returned plan as read-only. It is bound to these features,
        neighbor count, graph budget and reporting rounds. It is not saved in
        network checkpoints and is unnecessary for inference.
        """
        from .edge_sampling import EdgeSampler
        from .graph import build_fuzzy_graph

        values = self._validate_training_input(X)
        synchronize(self.device)
        started = perf_counter()
        graph = build_fuzzy_graph(values, self.n_neighbors, device=self.device,
            query_block_size=self.knn_query_block_size, ref_block_size=self.knn_ref_block_size)
        sampler = EdgeSampler(graph, self.n_epochs, graph_epochs=self.graph_epochs,
            random_state=random_state)
        features = values.detach().cpu().clone()
        digest = sha256()
        for tensor in (features, sampler.positive_edges, sampler.repeat_counts,
                       sampler._schedule_phases):
            digest.update(memoryview(tensor.detach().cpu().contiguous().numpy()))
        synchronize(self.device)
        metadata = dict(sha256=digest.hexdigest(), seed=random_state,
            setup_seconds=perf_counter()-started, sampling_mode='scheduled',
            graph_epochs=sampler.graph_epochs, n_epochs=self.n_epochs,
            knn_blocks=dict(query=self.knn_query_block_size,
                            reference=self.knn_ref_block_size or self.knn_query_block_size))
        return PositiveSamplingPlan(features, self.n_neighbors, sampler, metadata)

    def fit(
        self,
        X,
        resample_negatives: bool = True,
        random_state: int = 0,
        verbose: bool = True,
        *,
        epoch_callback=None,
        positive_plan=None,
        logger=None,
    ) -> "ParametricUMAP":
        """Fit the model using X as training data.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data. Can be numpy array or torch tensor.
        resample_negatives : bool, optional (default=True)
            Compatibility argument; negatives are always regenerated per batch.
        random_state : int or None, optional (default=0)
            Seed for initialization, dropout and edge sampling. Restores the
            caller's Torch RNG state after fitting. None leaves RNGs unseeded.
            An existing network is retained rather than reinitialized.
        verbose : bool, optional (default=True)
            Whether to display progress bars and print statements.
        epoch_callback : callable, optional
            Called with (backend, completed_epoch) after recording each epoch.
        positive_plan : optional
            Read-only result of prepare_positive_plan, sharing fixed per-edge schedules.

        Notes
        -----
        Features and edge sampling follow self.device.
        Positive edges are divided across training epochs before batching.
        Partial batches are retained (drop_last=False). With BatchNorm enabled,
        a singleton tail is rebalanced with the preceding batch: [B-1, 2] for
        B >= 3, or a merged batch of three for B = 2. No edges are dropped.

        Returns
        -------
        self : ParametricUMAP
            The fitted model.

        """
        arguments = dict(resample_negatives=resample_negatives,
                         random_state=random_state, verbose=verbose, epoch_callback=epoch_callback,
                         positive_plan=positive_plan, logger=logger)
        if random_state is None:
            return self._fit(X, **arguments)
        device = torch.device(self.device)
        rng_type = device.type if device.type in ('cuda', 'mps') else 'cuda'
        devices = ([device.index if device.index is not None else torch.cuda.current_device()]
                   if device.type == 'cuda' else [0] if device.type == 'mps' else [])
        with torch.random.fork_rng(devices=devices, device_type=rng_type):
            torch.random.default_generator.manual_seed(int(random_state))
            if device.type == 'cuda':
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(int(random_state))
            elif device.type == 'mps':
                torch.mps.manual_seed(int(random_state))
            return self._fit(X, **arguments)

    def _fit(self, X, resample_negatives=True, random_state=0,
             verbose=True, *, epoch_callback=None, positive_plan=None, logger=None):
        synchronize(self.device)
        fit_started = perf_counter()
        X = self._validate_training_input(X)
        if positive_plan is not None:
            graph_epochs = self.n_epochs if self.graph_epochs is None else self.graph_epochs
            if (positive_plan.n_neighbors != self.n_neighbors or
                    positive_plan.sampler.n_epochs != self.n_epochs or
                    positive_plan.sampler.graph_epochs != graph_epochs or
                    not torch.equal(positive_plan.features, X.detach().cpu())):
                raise ValueError('Positive sampling plan does not match the training data or graph budget.')
        if self.model is None:
            self._init_model(X.shape[1])
            self.network.init_pca_residual(X)
        elif self.network.input_dim != X.shape[1]:
            raise ValueError(
                f'X has {X.shape[1]} features, but the existing network expects '
                f'{self.network.input_dim} features.')
        result = TrainingResult(history=self.history, training_budget=self.training_budget,
                                experiment_metadata=implementation_metadata(self.network, random_state,
                                    negative_sampling=self.negative_sampling,
                                    negative_sample_rate=self.negative_sample_rate))
        self._apply_training_result(result)
        options = TrainingOptions(
            device=self.device, n_neighbors=self.n_neighbors, learning_rate=self.learning_rate,
            n_epochs=self.n_epochs, batch_size=self.batch_size, use_batchnorm=self.use_batchnorm,
            use_dropout=self.use_dropout, a=self.a, b=self.b, correlation_weight=self.correlation_weight,
            random_state=random_state, verbose=verbose,
            negative_diagnostics=self.negative_diagnostics,
            sampling_group_size=self.sampling_group_size,
            detailed_timing=self.detailed_timing,
            cache_graph=self.cache_graph, graph_epochs=self.graph_epochs,
            negative_sampling=self.negative_sampling,
            negative_sample_rate=self.negative_sample_rate,
            knn_query_block_size=self.knn_query_block_size,
            knn_ref_block_size=self.knn_ref_block_size,
            logger=logger)

        def notify(result, epoch):
            self._apply_training_result(result)
            was_training = self.model.training
            try:
                epoch_callback(self, epoch)
            finally:
                self.model.train(was_training)

        try:
            train(self.model, X, options, result, fit_started=fit_started,
                  epoch_callback=notify if epoch_callback is not None else None,
                  positive_plan=positive_plan)
        finally:
            self._apply_training_result(result)
        self.is_fitted = True
        return self

    def _apply_training_result(self, result):
        self.history = result.history
        self.training_budget = result.training_budget
        self.stage_timings = result.stage_timings
        self.experiment_metadata = result.experiment_metadata

    def transform(self, X, *, batch_size: int | None = None, output_device: torch.device | str = 'cpu') -> torch.Tensor:
        """Apply dimensionality reduction to X.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            New data to transform. Can be numpy array or torch tensor.
        batch_size : int, optional
            If provided, process the input in batches of this size to avoid
            out-of-memory errors on large inputs. By default the entire input
            is processed in a single forward pass.

        output_device : str or torch.device, optional (default='cpu')
            Destination for projected coordinates; computation uses self.device.

        Returns
        -------
        X_new : torch.Tensor of shape (n_samples, n_components)
            Transformed data in the low-dimensional space, returned on output_device (CPU by default).

        Raises
        ------
        RuntimeError
            If the model has not been fitted.

        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before transform")

        X = torch.as_tensor(X, dtype=torch.float32).detach()
        if X.ndim != 2 or not torch.isfinite(X).all():
            raise ValueError('Expected finite two-dimensional projection inputs.')
        if X.shape[1] != self.network.input_dim:
            msg = f"X has {X.shape[1]} features, but model was fitted with {self.network.input_dim} features"
            raise ValueError(msg)

        if batch_size is not None and (isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1):
            raise ValueError('batch_size must be positive.')
        output_device = torch.device(output_device)
        if not len(X):
            return torch.empty((0, self.n_components), dtype=torch.float32, device=output_device)
        was_training = self.model.training
        try:
            self.model.eval()
            with torch.no_grad():
                parts = [self.model(batch.to(self.device)).to(output_device)
                         for batch in X.split(batch_size or len(X))]
                projected = torch.cat(parts, dim=0)
            if not torch.isfinite(projected).all():
                raise FloatingPointError('Invalid Parametric UMAP projection coordinates.')
            return projected
        finally:
            self.model.train(was_training)

    def fit_transform(
        self,
        X,
        resample_negatives: bool = True,
        random_state: int = 0,
        verbose: bool = True,
        *,
        output_device: torch.device | str = 'cpu',
    ) -> torch.Tensor:
        """Fit the model with X and apply the dimensionality reduction on X.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data. Can be numpy array or torch tensor.
        resample_negatives : bool, optional (default=True)
            Compatibility argument; negatives are always regenerated per batch.
        random_state : int, optional (default=0)
            Random state for reproducibility.
        verbose : bool, optional (default=True)
            Whether to display progress bars and print statements.

        output_device : str or torch.device, optional (default='cpu')
            Destination for projected coordinates; computation uses self.device.

        Returns
        -------
        X_new : torch.Tensor of shape (n_samples, n_components)
            Transformed data in the low-dimensional space, returned on output_device (CPU by default).

        """
        self.fit(
            X,
            resample_negatives=resample_negatives,
            random_state=random_state,
            verbose=verbose,
        )
        return self.transform(X, output_device=output_device)

    def save(self, path: str) -> None:
        """Save the model to a file.

        Preserves constructor training settings for later refitting. Optimizer
        and RNG states are not saved, so this is not an exact-resume checkpoint.

        Parameters
        ----------
        path : str
            Path to save the model.

        Raises
        ------
        RuntimeError
            If the model has not been fitted.

        """
        if not self.is_fitted:
            raise RuntimeError("Model must be fitted before saving")

        save_dict = {
            "experiment_metadata": self.experiment_metadata,
            "model_state_dict": self.network.state_dict(),
            "input_dim": self.network.input_dim,
            "n_components": self.n_components,
            "hidden_dim": self.hidden_dim,
            "n_layers": self.n_layers,
            "hidden_dims": self.hidden_dims,
            "activation": self.activation,
            "min_dist": self.min_dist,
            "spread": self.spread,
            "n_neighbors": self.n_neighbors,
            "n_epochs": self.n_epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "compile_model": self.compile_model,
            "negative_diagnostics": self.negative_diagnostics,
            "sampling_group_size": self.sampling_group_size,
            "detailed_timing": self.detailed_timing,
            "cache_graph": self.cache_graph,
            "graph_epochs": self.graph_epochs,
            "negative_sampling": self.negative_sampling,
            "negative_sample_rate": self.negative_sample_rate,
            "knn_query_block_size": self.knn_query_block_size,
            "knn_ref_block_size": self.knn_ref_block_size,
            "a": self.a,
            "b": self.b,
            "correlation_weight": self.correlation_weight,
            "use_batchnorm": self.use_batchnorm,
            "use_dropout": self.use_dropout,
        }

        torch.save(save_dict, path)

    @classmethod
    def load(cls, path: str, device: str | None = None) -> "ParametricUMAP":
        """Load a saved model.

        Parameters
        ----------
        path : str
            Path to the saved model.
        device : str, optional
            Device to load the model to. Auto-detected if not specified.

        Returns
        -------
        model : ParametricUMAP
            The loaded model instance.

        """
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            else:
                device = "cpu"
        save_dict = torch.load(path, map_location=device, weights_only=True)

        # Removed occurrence-weighted sampling is migrated for future refits;
        # stored weights and historical experiment metadata remain intact.
        negative_sampling = save_dict.get('negative_sampling', 'conditional_unique')
        if negative_sampling == 'conditional_occurrences':
            negative_sampling = 'conditional_unique'

        # Create instance with saved parameters
        instance = cls(
            n_components=save_dict["n_components"],
            hidden_dim=save_dict["hidden_dim"],
            n_layers=save_dict["n_layers"],
            hidden_dims=save_dict.get('hidden_dims'),
            activation=save_dict.get('activation', 'relu'),
            min_dist=save_dict.get('min_dist', 0.1),
            spread=save_dict.get('spread', 1.0),
            n_neighbors=save_dict.get('n_neighbors', 15),
            n_epochs=save_dict.get('n_epochs', 10),
            batch_size=save_dict.get('batch_size', 1024),
            learning_rate=save_dict.get('learning_rate', 1e-3),
            compile_model=save_dict.get('compile_model', False),
            negative_diagnostics=save_dict.get('negative_diagnostics', False),
            sampling_group_size=save_dict.get('sampling_group_size', 8),
            detailed_timing=save_dict.get('detailed_timing', False),
            cache_graph=save_dict.get('cache_graph', True),
            graph_epochs=save_dict.get('graph_epochs'),
            negative_sampling=negative_sampling,
            negative_sample_rate=save_dict.get('negative_sample_rate', 5),
            knn_query_block_size=save_dict.get('knn_query_block_size', 1024),
            knn_ref_block_size=save_dict.get('knn_ref_block_size', None),
            a=save_dict["a"],
            b=save_dict["b"],
            correlation_weight=save_dict["correlation_weight"],
            device=device,
            use_batchnorm=save_dict["use_batchnorm"],
            use_dropout=save_dict["use_dropout"],
        )

        input_dim = save_dict.get("input_dim") or save_dict["model_state_dict"]["linear_skip.weight"].shape[1]
        instance._init_model(input_dim=input_dim)
        instance.network.load_state_dict(save_dict["model_state_dict"])
        if any(not torch.isfinite(value).all() for value in instance.network.state_dict().values()):
            raise ValueError('Parametric UMAP checkpoint contains non-finite tensors.')
        instance.experiment_metadata = save_dict.get('experiment_metadata', {})
        instance.network.initialization = instance.experiment_metadata.get('initialization', 'unknown_legacy')
        instance.is_fitted = True

        return instance


VENDOR_COMMIT = '8edcbe3e7bfea442ff9bf7ff39738943dc31e1c6'


class VendoredParametricUMAP:
    def __init__(self, input_dim, hidden_dims, output_dim, device='cpu', *, activation='gelu'):
        self.input_dim = input_dim
        self.hidden_dims = tuple(hidden_dims)
        if not self.hidden_dims or any(isinstance(w, bool) or not isinstance(w, int) or w < 1
                                       for w in self.hidden_dims):
            raise ValueError('hidden_dims must contain positive integer widths')
        self.output_dim = output_dim
        self.device = str(device)
        self.activation = activation
        self.network = None
        self.input_mean = torch.zeros(input_dim, dtype=torch.float32, device=self.device)
        self.input_scale = 1.0
        self.history = []
        self.curve = {}
        self.training_budget = {}
        self.stage_timings = {}
        self.experiment_metadata = {}

    def _raw_features(self, latent):
        values = torch.as_tensor(latent, dtype=torch.float32, device=self.device).detach()
        if values.ndim != 2 or values.shape[1] != self.input_dim or not torch.isfinite(values).all():
            raise ValueError('Expected finite latent features matching the fitted UMAP input dimension.')
        return values

    def _features(self, latent):
        # Retain saved preprocessing for inference from older checkpoints.
        values = self._raw_features(latent)
        return ((values - self.input_mean) * self.input_scale).contiguous()

    def fit(self, latent, cfg, neighbors, min_dist, *, epoch_callback=None, output_device='cpu', logger=None):
        if isinstance(cfg.batch_size, bool) or not isinstance(cfg.batch_size, int) or cfg.batch_size < 2:
            raise ValueError('batch_size must be an integer >= 2.')
        values = self._raw_features(latent).contiguous()
        # Commit a complete replacement only after fit and projection succeed.
        candidate = VendoredParametricUMAP(self.input_dim, self.hidden_dims, self.output_dim,
                                          self.device, activation=self.activation)
        candidate.input_mean = values.mean(dim=0).detach().clone()
        rms = float((values - candidate.input_mean).double().square().mean().sqrt())
        candidate.input_scale = (1.0 / rms) if rms > 0 else 1.0
        norm_values = ((values - candidate.input_mean) * candidate.input_scale).contiguous()
        a, b = map(float, find_ab_params(spread=1.0, min_dist=min_dist, device=self.device))
        model = ParametricUMAP(n_components=self.output_dim, hidden_dim=self.hidden_dims[0],
                        hidden_dims=self.hidden_dims, n_layers=len(self.hidden_dims), activation=self.activation,
                        n_neighbors=neighbors, min_dist=min_dist, a=a, b=b, correlation_weight=0.1,
                        learning_rate=cfg.parametric_lr, n_epochs=cfg.layout_epochs,
                        batch_size=8 * cfg.batch_size, device=self.device,
                        use_batchnorm=False, use_dropout=False)

        candidate.curve = dict(a=a, b=b, n_neighbors=neighbors, min_dist=min_dist, correlation_weight=0.1)

        def notify(backend, epoch):
            snapshot = VendoredParametricUMAP(self.input_dim, self.hidden_dims, self.output_dim, self.device, activation=self.activation)
            snapshot.network = backend.network
            snapshot.input_mean = candidate.input_mean.clone()
            snapshot.input_scale = candidate.input_scale
            snapshot.curve = dict(candidate.curve)
            snapshot.history = [dict(row) for row in backend.history]
            snapshot.training_budget = dict(backend.training_budget)
            snapshot.stage_timings = dict(backend.stage_timings)
            snapshot.experiment_metadata = dict(backend.experiment_metadata)
            was_training = backend.model.training
            try:
                epoch_callback(snapshot, epoch)
            finally:
                backend.model.train(was_training)

        model.fit(norm_values, random_state=cfg.seed, verbose=cfg.verbose > 0,
                  epoch_callback=notify if epoch_callback is not None else None,
                  logger=logger)
        candidate.network = model.network.eval()
        candidate.history = list(model.history)
        candidate.training_budget = dict(model.training_budget)
        candidate.stage_timings = dict(model.stage_timings)
        candidate.experiment_metadata = dict(model.experiment_metadata)
        points = candidate.transform(values, cfg.resolved_eval_batch_size, output_device=output_device)
        self.__dict__.update(candidate.__dict__)
        return points

    @torch.no_grad()
    def transform(self, latent, batch_size=1024, *, output_device='cpu'):
        output_device = torch.device(output_device)
        if self.network is None:
            raise RuntimeError('Missing fitted Parametric UMAP network.')
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError('eval_batch_size must be positive.')
        values = self._features(latent)
        if not len(values):
            return torch.empty((0, self.output_dim), dtype=torch.float32, device=output_device)
        self.network.eval()
        points = torch.cat([self.network(torch.as_tensor(values[start:start + batch_size], device=self.device))
                            .detach().to(output_device) for start in range(0, len(values), batch_size)])
        if not torch.isfinite(points).all():
            raise FloatingPointError('Invalid Parametric UMAP projection coordinates.')
        return points

    def checkpoint(self):
        if self.network is None:
            raise RuntimeError('Cannot save an unfitted Parametric UMAP network.')
        return dict(backend='fcarli_umap', format_version=1, upstream_commit=VENDOR_COMMIT,
                    experiment_metadata=dict(self.experiment_metadata),
                    input_dim=self.input_dim, hidden_dims=self.hidden_dims, output_dim=self.output_dim,
                    activation=self.network.activation, stage_timings=dict(self.stage_timings),
                    input_mean=self.input_mean.detach().cpu().clone(), input_scale=self.input_scale, curve=dict(self.curve),
                    training_budget=dict(self.training_budget),
                    state_dict={k: v.detach().cpu().clone() for k, v in self.network.state_dict().items()})

    @classmethod
    def from_checkpoint(cls, state, device):
        if state.get('format_version') != 1:
            raise ValueError('Unsupported vendored Parametric UMAP checkpoint format.')
        activation = state.get('activation', 'gelu')
        model = cls(state['input_dim'], state['hidden_dims'], state['output_dim'], device, activation=activation)
        model.input_mean = torch.as_tensor(state['input_mean'], dtype=torch.float32, device=device).clone()
        model.input_scale = float(state['input_scale'])
        if (model.input_mean.shape != (model.input_dim,) or not torch.isfinite(model.input_mean).all()
                or not torch.isfinite(torch.tensor(model.input_scale, dtype=torch.float32, device='cpu')) or model.input_scale <= 0):
            raise ValueError('Invalid Parametric UMAP checkpoint normalization.')
        model.network = MLP(model.input_dim, model.hidden_dims[0], model.output_dim,
                            hidden_dims=model.hidden_dims, activation=activation).to(device)
        model.network.load_state_dict(state['state_dict'], strict=True)
        if any(not torch.isfinite(v).all() for v in model.network.state_dict().values()):
            raise ValueError('Parametric UMAP checkpoint contains non-finite tensors.')
        model.network.eval()
        model.curve = dict(state['curve'])
        model.training_budget = dict(state.get('training_budget', {}))
        model.stage_timings = dict(state.get('stage_timings', {}))
        model.experiment_metadata = dict(state.get('experiment_metadata', {}))
        model.network.initialization = model.experiment_metadata.get('initialization', 'unknown_legacy')
        return model
