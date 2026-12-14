import random
from contextlib import contextmanager

# Compatibility boundary: external sklearn/UMAP stages may consume NumPy's
# global RNG. Torch RNG state cannot restore it; keep explicit isolation here.
import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Sampler


def seed_everything(seed: int | None = 123, *, deterministic: bool = True) -> None:
    """Seed Python, NumPy, and PyTorch; None leaves RNGs and backend flags unchanged."""
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(deterministic, warn_only=False)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


@contextmanager
def isolated_random_state(seed: int | None):
    """Isolate seeded RNGs; None uses the caller's RNGs without saving or restoring them."""
    if seed is None:
        yield
        return
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_initialized() else []
    with torch.random.fork_rng(devices=devices):
        try:
            random.seed(seed)
            np.random.seed(seed % (2 ** 32))
            torch.random.default_generator.manual_seed(seed)
            for device in devices:
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(seed)
            yield
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)


class UniformBatchSampler(Sampler[Tensor]):
    """Independent device-local permutations, retaining the unpadded tail."""

    def __init__(self, n_samples, batch_size, seed, device):
        if isinstance(n_samples, bool) or not isinstance(n_samples, int) or n_samples < 1:
            raise ValueError("n_samples must be a positive integer.")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer.")
        self.n_samples, self.batch_size = n_samples, batch_size
        self.device = torch.device(device)
        self.generator = torch.Generator(device=self.device)
        if seed is None:
            self.generator.seed()
        else:
            self.generator.manual_seed(seed)

    def __iter__(self):
        indices = torch.randperm(self.n_samples, generator=self.generator, device=self.device)
        yield from indices.split(self.batch_size)

    def __len__(self):
        return (self.n_samples + self.batch_size - 1) // self.batch_size


def prepare_uniform_batch_sampler(
    n_samples: int, batch_size: int, seed: int | None, *, device=None,
) -> UniformBatchSampler:
    """Shuffle on the selected device with a private RNG and no tail padding."""
    if device is None or str(device) == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return UniformBatchSampler(n_samples, batch_size, seed, device)


def kernel_to_neighbor_table(kernel: Tensor, max_neighbors: int) -> Tensor:
    """Convert a square affinity kernel to a bounded neighbor table on its device.

    Self-loops and non-positive or non-finite edges are removed. Rows are
    padded with ``-1`` when fewer than ``max_neighbors`` valid edges exist.
    """
    if not isinstance(kernel, Tensor):
        raise TypeError("kernel must be a torch.Tensor.")
    if kernel.dim() != 2 or kernel.shape[0] != kernel.shape[1]:
        raise ValueError("kernel must be a square 2D tensor.")
    if torch.is_complex(kernel):
        raise TypeError("kernel must contain real-valued affinities.")
    if isinstance(max_neighbors, bool) or not isinstance(max_neighbors, int):
        raise TypeError("max_neighbors must be an int.")
    if max_neighbors < 0:
        raise ValueError("max_neighbors must be non-negative.")

    n_nodes = kernel.shape[0]
    width = min(max_neighbors, max(n_nodes - 1, 0))
    table = torch.full((n_nodes, width), -1, dtype=torch.long, device=kernel.device)
    if n_nodes <= 1 or width == 0:
        return table

    if kernel.layout == torch.strided:
        scores = kernel.detach()
        if not torch.is_floating_point(scores):
            scores = scores.to(dtype=torch.float32)
        valid = torch.isfinite(scores) & (scores > 0)
        scores = torch.where(valid, scores, torch.full_like(scores, -torch.inf))
        scores.fill_diagonal_(-torch.inf)
        values, columns = torch.topk(scores, k=width, dim=1, largest=True, sorted=True)
        return torch.where(
            torch.isfinite(values),
            columns.to(dtype=torch.long),
            torch.full_like(columns, -1, dtype=torch.long),
        )

    sparse = kernel.detach().to_sparse_coo().coalesce()
    rows, columns = sparse.indices()
    values = sparse.values()
    valid = (
        (rows != columns)
        & torch.isfinite(values)
        & (values > 0)
    )
    rows = rows[valid]
    columns = columns[valid]
    values = values[valid]
    if rows.numel() == 0:
        return table

    counts = torch.bincount(rows, minlength=n_nodes)
    offsets_list = torch.cat([counts.new_zeros(1), counts.cumsum(0)]).cpu().tolist()
    for row in torch.nonzero(counts, as_tuple=False).flatten().cpu().tolist():
        start = offsets_list[row]
        end = offsets_list[row + 1]
        row_values = values[start:end]
        row_columns = columns[start:end]
        order = torch.argsort(row_values, descending=True, stable=True)[:width]
        selected = row_columns[order].to(dtype=torch.long)
        table[row, : selected.numel()] = selected
    return table


class GroupedNeighborhoodBatchSampler(Sampler[Tensor]):
    """Build batches from fixed-size groups with broad center coverage.

    With landmark assignments, every group contains samples from one landmark.
    Without landmarks, every group contains one center sample and candidates
    from its one-hop graph neighborhood. Center landmarks or samples are
    drawn from shuffled orders to distribute every batch across the training
    set instead of repeatedly concentrating on a few local regions.
    """

    def __init__(
        self,
        n_samples: int,
        batch_size: int,
        samples_per_group: int = 4,
        cluster_labels: Tensor | None = None,
        node_neighbors: Tensor | None = None,
        drop_last: bool = False,
        seed: int | None = None,
        device=None,
    ) -> None:
        if isinstance(n_samples, bool) or not isinstance(n_samples, int):
            raise TypeError("n_samples must be an int.")
        if n_samples < 0:
            raise ValueError("n_samples must be non-negative.")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            raise TypeError("batch_size must be an int.")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive.")
        if (
            isinstance(samples_per_group, bool)
            or not isinstance(samples_per_group, int)
        ):
            raise TypeError("samples_per_group must be an int.")
        if samples_per_group <= 0:
            raise ValueError("samples_per_group must be positive.")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise TypeError("seed must be an int or None.")

        self.n_samples = n_samples
        self.batch_size = batch_size
        self.samples_per_group = samples_per_group
        self.drop_last = drop_last
        if device is None:
            source = cluster_labels if cluster_labels is not None else node_neighbors
            device = source.device if isinstance(source, Tensor) else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.device = torch.device(device)
        self.generator = torch.Generator(device=self.device)
        self._cpu_generator = torch.Generator(device="cpu")
        if seed is None:
            self.generator.seed()
            self._cpu_generator.seed()
        else:
            self.generator.manual_seed(seed)
            self._cpu_generator.manual_seed(seed)

        if self.drop_last:
            self.n_batches = self.n_samples // self.batch_size
        else:
            self.n_batches = (self.n_samples + self.batch_size - 1) // self.batch_size

        self.cluster_labels: Tensor | None = None
        self.unique_clusters: Tensor | None = None
        self.cluster_to_samples: tuple[Tensor, ...] | None = None
        self.node_neighbors: Tensor | None = None
        self._sample_neighbors_cpu: list[list[int]] | None = None
        self._landmark_order: list[int] = []
        self._landmark_cursor = 0
        self._landmark_sample_orders: list[Tensor] | None = None
        self._landmark_sample_cursors: list[int] | None = None
        self._sample_center_order: list[int] = []
        self._sample_center_cursor = 0
        self._configure_landmarks(cluster_labels)
        if self.cluster_labels is None:
            self._configure_sample_graph(node_neighbors)

    def _configure_landmarks(self, cluster_labels: Tensor | None) -> None:
        if cluster_labels is None or self.n_samples == 0:
            return
        if not isinstance(cluster_labels, Tensor):
            raise TypeError("cluster_labels must be a torch.Tensor or None.")
        if cluster_labels.dim() != 1 or cluster_labels.numel() != self.n_samples:
            raise ValueError("cluster_labels must have one entry per sample.")
        if (
            cluster_labels.dtype == torch.bool
            or torch.is_floating_point(cluster_labels)
            or torch.is_complex(cluster_labels)
        ):
            raise TypeError("cluster_labels must contain integer landmark indices.")

        labels = cluster_labels.detach().to(device=self.device, dtype=torch.long)
        unique_clusters, inverse = torch.unique(
            labels,
            sorted=True,
            return_inverse=True,
        )
        counts = torch.bincount(inverse, minlength=unique_clusters.numel())
        sample_order = torch.argsort(inverse, stable=True)
        offsets = torch.cat([counts.new_zeros(1), counts.cumsum(0)])

        self.cluster_labels = labels
        self.unique_clusters = unique_clusters
        self.cluster_to_samples = tuple(
            sample_order[int(offsets[index]) : int(offsets[index + 1])]
            for index in range(unique_clusters.numel())
        )

    def _configure_sample_graph(
        self,
        node_neighbors: Tensor | None,
    ) -> None:
        if node_neighbors is None or self.n_samples == 0:
            return
        if not isinstance(node_neighbors, Tensor):
            raise TypeError("node_neighbors must be a torch.Tensor or None.")
        if node_neighbors.dim() != 2:
            raise ValueError("node_neighbors must be a 2D tensor.")
        if (
            node_neighbors.dtype == torch.bool
            or torch.is_floating_point(node_neighbors)
            or torch.is_complex(node_neighbors)
        ):
            raise TypeError("node_neighbors must contain integer node indices.")

        neighbors = node_neighbors.detach().to(device=self.device, dtype=torch.long)
        if neighbors.shape[0] != self.n_samples:
            raise ValueError("node_neighbors must have one row per sample.")
        if bool(((neighbors < -1) | (neighbors >= self.n_samples)).any()):
            raise ValueError("node_neighbors contains an out-of-range sample index.")
        self.node_neighbors = neighbors
        # Pre-filter self-loops and padding once on CPU so batch iteration incurs zero device syncs.
        rows_cpu = neighbors.cpu().tolist()
        self._sample_neighbors_cpu = [
            list(dict.fromkeys(nb for nb in row if nb >= 0 and nb != row_idx))
            for row_idx, row in enumerate(rows_cpu)
        ]

    @property
    def mode(self) -> str:
        if self.cluster_to_samples is not None:
            return "landmark"
        if self.node_neighbors is not None:
            return "sample_graph"
        return "uniform"

    def _iter_uniform(self):
        indices = torch.randperm(self.n_samples, generator=self.generator, device=self.device)
        for batch_id in range(self.n_batches):
            start = batch_id * self.batch_size
            batch = indices[start : start + self.batch_size]
            if batch.numel() < self.batch_size and not self.drop_last:
                needed = self.batch_size - batch.numel()
                repeats = (needed + self.n_samples - 1) // self.n_samples
                extra = indices.repeat(repeats)[:needed]
                batch = torch.cat([batch, extra])
            yield batch

    def _iter_landmarks(self):
        assert self.cluster_to_samples is not None
        n_clusters = len(self.cluster_to_samples)
        if not self._landmark_order:
            self._landmark_order = torch.randperm(
                n_clusters,
                generator=self.generator, device=self.device,
            ).tolist()
        if self._landmark_sample_orders is None:
            self._landmark_sample_orders = [
                samples[torch.randperm(samples.numel(), generator=self.generator, device=self.device)]
                for samples in self.cluster_to_samples
            ]
            self._landmark_sample_cursors = [0] * n_clusters

        def next_cluster() -> int:
            if self._landmark_cursor >= n_clusters:
                self._landmark_order = torch.randperm(
                    n_clusters,
                    generator=self.generator, device=self.device,
                ).tolist()
                self._landmark_cursor = 0
            cluster = self._landmark_order[self._landmark_cursor]
            self._landmark_cursor += 1
            return cluster

        def draw_cluster_samples(cluster: int, count: int) -> Tensor:
            assert self._landmark_sample_orders is not None
            assert self._landmark_sample_cursors is not None
            chunks: list[Tensor] = []
            remaining = count
            while remaining > 0:
                order = self._landmark_sample_orders[cluster]
                cursor = self._landmark_sample_cursors[cluster]
                if cursor >= order.numel():
                    base = self.cluster_to_samples[cluster]
                    order = base[
                        torch.randperm(base.numel(), generator=self.generator, device=self.device)
                    ]
                    self._landmark_sample_orders[cluster] = order
                    cursor = 0
                take = min(remaining, order.numel() - cursor)
                chunks.append(order[cursor : cursor + take])
                self._landmark_sample_cursors[cluster] = cursor + take
                remaining -= take
            return torch.cat(chunks)

        for _ in range(self.n_batches):
            chunks: list[Tensor] = []
            remaining = self.batch_size
            while remaining > 0:
                group_size = min(self.samples_per_group, remaining)
                chunks.append(draw_cluster_samples(next_cluster(), group_size))
                remaining -= group_size
            batch = torch.cat(chunks)
            order = torch.randperm(batch.numel(), generator=self.generator, device=self.device)
            yield batch[order]

    def _iter_sample_graph(self):
        assert self.node_neighbors is not None
        assert self._sample_neighbors_cpu is not None
        cpu_gen = self._cpu_generator
        neighbors_cpu = self._sample_neighbors_cpu
        if not self._sample_center_order:
            self._sample_center_order = torch.randperm(
                self.n_samples,
                generator=cpu_gen,
                device="cpu",
            ).tolist()

        def draw_centers(count: int) -> list[int]:
            unique_target = min(count, self.n_samples)
            centers: list[int] = []
            selected: set[int] = set()
            while len(centers) < unique_target:
                if self._sample_center_cursor >= self.n_samples:
                    new_order = torch.randperm(
                        self.n_samples,
                        generator=cpu_gen,
                        device="cpu",
                    ).tolist()
                    if selected:
                        new_order = [
                            center for center in new_order if center not in selected
                        ] + [center for center in new_order if center in selected]
                    self._sample_center_order = new_order
                    self._sample_center_cursor = 0
                center = self._sample_center_order[self._sample_center_cursor]
                self._sample_center_cursor += 1
                if center not in selected:
                    centers.append(center)
                    selected.add(center)
            if count > unique_target:
                centers.extend(
                    torch.randint(
                        self.n_samples,
                        (count - unique_target,),
                        generator=cpu_gen,
                        device="cpu",
                    ).tolist()
                )
            return centers

        for _ in range(self.n_batches):
            n_groups = (
                self.batch_size + self.samples_per_group - 1
            ) // self.samples_per_group
            centers = draw_centers(n_groups)
            batch_list = list(centers)
            used = bytearray(self.n_samples)
            for center in centers:
                used[center] = 1
            group_sizes = [self.samples_per_group] * n_groups
            group_sizes[-1] = self.batch_size - self.samples_per_group * (n_groups - 1)
            remaining = self.batch_size - len(centers)
            for center, group_size in zip(centers, group_sizes, strict=True):
                if remaining <= 0:
                    break
                capacity = min(group_size - 1, remaining)
                if capacity <= 0:
                    continue
                candidates = [nb for nb in neighbors_cpu[center] if not used[nb]]
                if not candidates:
                    continue
                if len(candidates) <= capacity:
                    selected = candidates
                else:
                    perm = torch.randperm(
                        len(candidates), generator=cpu_gen, device="cpu",
                    )[:capacity].tolist()
                    selected = [candidates[idx] for idx in perm]
                batch_list.extend(selected)
                for nb in selected:
                    used[nb] = 1
                remaining -= len(selected)
            if remaining > 0:
                order = torch.randperm(self.n_samples, generator=cpu_gen, device="cpu").tolist()
                for idx in order:
                    if not used[idx]:
                        batch_list.append(idx)
                        used[idx] = 1
                        remaining -= 1
                        if remaining == 0:
                            break
            if remaining > 0:
                batch_list.extend(
                    torch.randint(
                        self.n_samples, (remaining,), generator=cpu_gen, device="cpu",
                    ).tolist()
                )
            batch_cpu = torch.tensor(batch_list, dtype=torch.long, device="cpu")
            order = torch.randperm(batch_cpu.numel(), generator=cpu_gen, device="cpu")
            yield batch_cpu[order].to(self.device)

    def __iter__(self):
        if self.mode == "landmark":
            yield from self._iter_landmarks()
        elif self.mode == "sample_graph":
            yield from self._iter_sample_graph()
        else:
            yield from self._iter_uniform()

    def __len__(self) -> int:
        return self.n_batches


def prepare_batch_sampler(
    *,
    n_samples: int,
    cluster_labels: Tensor | None = None,
    batch_size: int = 256,
    samples_per_group: int = 4,
    node_neighbors: Tensor | None = None,
    drop_last: bool = False,
    seed: int | None = 123,
    device=None,
) -> GroupedNeighborhoodBatchSampler:
    """Build the shared landmark-group/sample-neighborhood index sampler."""
    return GroupedNeighborhoodBatchSampler(
        n_samples=n_samples,
        batch_size=batch_size,
        samples_per_group=samples_per_group,
        cluster_labels=cluster_labels,
        node_neighbors=node_neighbors,
        drop_last=drop_last,
        seed=seed,
        device=device,
    )
