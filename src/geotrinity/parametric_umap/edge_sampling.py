# Vendored from https://github.com/fcarli/parametric_umap/tree/main/parametric_umap
# Upstream commit: 8edcbe3e7bfea442ff9bf7ff39738943dc31e1c6
# Local adaptations are documented in UPSTREAM.md; BSD-3-Clause, see LICENSE.
"""Torch edge sampling with a fixed integer-repeat training budget."""

from copy import copy

import torch

NEGATIVE_SAMPLING_MODES = ('conditional_unique', 'batch_permutation')


def validate_negative_sampling(mode):
    if mode not in NEGATIVE_SAMPLING_MODES:
        raise ValueError(f'negative_sampling must be one of {NEGATIVE_SAMPLING_MODES}.')


def negative_sampling_metadata(mode):
    """Describe a mode already validated by the estimator/sampling entry point."""
    conditional = mode != 'batch_permutation'
    return dict(negative_sampling=mode,
        negative_sampling_mode=('batch_conditional_destination_with_replacement' if conditional
                                else 'batch_repeated_destination_permutation'),
        exclude_negative_self_pairs=conditional, exclude_negative_original_pairs=conditional,
        negative_self_pair_handling='exclude_before_sampling' if conditional else 'included',
        negative_empty_candidate_handling='positive_only' if conditional else 'not_applicable',
        negative_candidate_distribution=(
            'uniform_over_valid_unique_destinations' if conditional else
            'permutation_of_repeated_destination_occurrences'),
        negative_sampler=('sorted_destination_intervals_float32_inverse_cdf' if conditional else
                          'independent_batch_randperm'),
        negative_sample_rate_is_proposal_count=True)


class _NegativeWorkspace:
    """Reusable conditional-unique scratch for equal-sized batch groups."""
    def __init__(self, groups, count, rate, device):
        def empty(shape, dtype=torch.long):
            return torch.empty(shape, dtype=dtype, device=device)
        self.edges = empty((groups, count, 2))
        self.targets, self.order = empty((groups, count)), empty((groups, count))
        self.endpoints = empty((groups, count, 2))
        self.left, self.right, self.widths = [empty((groups, count, 2)) for _ in range(3)]
        self.available = empty((groups, count))
        self.has_candidates = empty((groups, count), torch.bool)
        self.uniform = empty((groups, count, rate), torch.float32)
        self.ranks, self.offsets, self.destinations = [empty((groups, count, rate)) for _ in range(3)]
        self.mask = empty((groups, count, rate), torch.bool)
        self.same = empty((groups, count), torch.bool)
        self.unique_starts = empty((groups, count), torch.bool)
        self.unique_groups = empty((groups, count))
        self.unique_scatter = empty((groups, count))
        self.unique_positions = empty((groups, 2 * count))
        self.unique_padding = empty((groups, count), torch.bool)
        self.unique_targets, self.unique_order = empty((groups, count)), empty((groups, count))
        self.unique_count = empty((groups, 1))
        self.positions = torch.arange(count, device=device).expand(groups, -1)
        self.discard_positions = self.positions + count
        self.nbytes = sum(value.numel() * value.element_size() for value in vars(self).values()
                          if isinstance(value, torch.Tensor))

    @torch.no_grad()
    def sample(self, generator):
        groups, count, _ = self.edges.shape
        torch.sort(self.edges[:, :, 1], dim=1, out=(self.targets, self.order))
        # Compact each row's unique destinations to a fixed B-wide tensor.
        # Padding avoids ragged outputs and host queries for CUDA lengths.
        self.unique_starts[:, 0].fill_(True)
        torch.ne(self.targets[:, 1:], self.targets[:, :-1], out=self.unique_starts[:, 1:])
        torch.cumsum(self.unique_starts, dim=1, dtype=torch.long, out=self.unique_groups)
        self.unique_count.copy_(self.unique_groups[:, -1:])
        self.unique_groups.sub_(1)
        # Unique starts write to distinct prefix slots. Other occurrences
        # write to their own tail slots, so scatter has no index collisions.
        torch.where(self.unique_starts, self.unique_groups, self.discard_positions,
                    out=self.unique_scatter)
        self.unique_positions.fill_(count)
        self.unique_positions.scatter_(1, self.unique_scatter, self.positions)
        first = self.unique_positions[:, :count]
        torch.eq(first, count, out=self.unique_padding)
        first.clamp_max_(count - 1)
        torch.gather(self.targets, 1, first, out=self.unique_targets)
        self.unique_targets.masked_fill_(self.unique_padding, torch.iinfo(torch.long).max)
        torch.gather(self.order, 1, first, out=self.unique_order)
        targets, order, candidate_count = self.unique_targets, self.unique_order, self.unique_count
        torch.minimum(self.edges[:, :, 0], self.edges[:, :, 1], out=self.endpoints[:, :, 0])
        torch.maximum(self.edges[:, :, 0], self.edges[:, :, 1], out=self.endpoints[:, :, 1])
        torch.searchsorted(targets, self.endpoints.reshape(groups, -1),
                           out=self.left.view(groups, -1))
        torch.searchsorted(targets, self.endpoints.reshape(groups, -1), right=True,
                           out=self.right.view(groups, -1))
        torch.sub(self.right, self.left, out=self.widths)
        torch.ne(self.endpoints[:, :, 0], self.endpoints[:, :, 1], out=self.same)
        self.widths[:, :, 1].mul_(self.same)
        torch.sum(self.widths, dim=2, out=self.available)
        torch.sub(candidate_count, self.available, out=self.available)
        torch.gt(self.available, 0, out=self.has_candidates)
        self.available.clamp_min_(1)
        torch.rand(self.uniform.shape, dtype=torch.float32, device=self.uniform.device,
                   generator=generator, out=self.uniform)
        self.uniform.mul_(self.available[:, :, None])
        self.ranks.copy_(self.uniform)
        for interval in range(2):
            torch.ge(self.ranks, self.left[:, :, interval, None], out=self.mask)
            torch.mul(self.mask, self.widths[:, :, interval, None], out=self.offsets)
            self.ranks.add_(self.offsets)
        self.ranks.clamp_max_(count - 1)
        torch.gather(order, 1, self.ranks.view(groups, -1),
                     out=self.destinations.view(groups, -1))
        return self.destinations, self.has_candidates[:, :, None]


class _PermutationWorkspace:
    """Shuffle repeated destination rows independently within each batch."""
    def __init__(self, groups, count, rate, device):
        self.destinations = torch.empty((groups, count, rate), dtype=torch.long, device=device)
        self.valid = torch.ones((groups, count, 1), dtype=torch.bool, device=device)
        self.nbytes = sum(value.numel() * value.element_size() for value in
                          (self.destinations, self.valid))

    @torch.no_grad()
    def sample(self, generator):
        rate = self.destinations.shape[2]
        for rows in self.destinations:
            torch.randperm(rows.numel(), generator=generator, device=rows.device, out=rows.view(-1))
            rows.div_(rate, rounding_mode='floor')
        return self.destinations, self.valid


class NegativeSamplingBuffers:
    """Prepare independent batch candidates in groups, retaining outputs until backward ends."""
    def __init__(self, device, generator, rate=5, *, diagnostics=False, group_size=8,
                 negative_sampling='conditional_unique'):
        if isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 1:
            raise ValueError('sampling group_size must be a positive integer.')
        self.device = torch.device(device)
        self.generator = generator
        self.rate = rate
        self.diagnostics = diagnostics
        self.group_size = group_size
        validate_negative_sampling(negative_sampling)
        self.negative_sampling = negative_sampling
        self._shared = {}
        self._groups = {}
        self._workspaces = {}
        self._scratch_limit = 64 * 1024**2

    def _workspace(self, groups, count):
        key = (groups, count)
        if key not in self._workspaces:
            if self.negative_sampling == 'batch_permutation':
                workspace = _PermutationWorkspace(groups, count, self.rate, self.generator.device)
            else:
                workspace = _NegativeWorkspace(groups, count, self.rate, self.generator.device)
            # Keep scratch bounded across changing full/tail batch shapes.
            while self._workspaces and (sum(item.nbytes for item in self._workspaces.values()) +
                                        workspace.nbytes > self._scratch_limit):
                self._workspaces.pop(next(iter(self._workspaces)))
            self._workspaces[key] = workspace
        return self._workspaces[key]

    def _outputs(self, position, groups, count):
        proposals = count * self.rate
        if count not in self._shared:
            rows = torch.arange(count, device=self.device)
            self._shared[count] = dict(
                source_rows=torch.cat((rows, rows.repeat_interleave(self.rate))),
                targets=torch.cat((torch.ones(count, dtype=torch.float32, device=self.device),
                                   torch.zeros(proposals, dtype=torch.float32, device=self.device))))
        key = (position, groups, count)
        if key not in self._groups:
            destinations = torch.empty((groups, count + proposals), dtype=torch.long, device=self.device)
            destinations[:, :count].copy_(torch.arange(count, device=self.device))
            data = dict(destination_rows=destinations,
                        negative_valid=torch.empty((groups, count, 1), dtype=torch.bool, device=self.device),
                        valid_count=torch.empty(groups, dtype=torch.float32, device=self.device),
                        no_candidate_count=torch.empty(groups, dtype=torch.float32, device=self.device),
                        unique_negative_count=torch.zeros(groups, dtype=torch.float32, device=self.device))
            blocks = [dict(self._shared[count], **{name: value[index] for name, value in data.items()})
                      for index in range(groups)]
            self._groups[key] = (data, blocks)
        return self._groups[key]

    @torch.no_grad()
    def prepare(self, positive_batches):
        """Prepare and retain every batch until all backwards in the round finish."""
        prepared = []
        active_groups, active_counts = set(), set()
        position = 0
        while position < len(positive_batches):
            groups, blocks = self._prepare_group(positive_batches, position)
            count = len(positive_batches[position])
            active_groups.add((position, groups, count))
            active_counts.add(count)
            prepared.extend(blocks)
            position += groups
        # Previous-round outputs are no longer needed. Keep current round
        # outputs independent until all its backwards complete.
        self._groups = {key: value for key, value in self._groups.items() if key in active_groups}
        self._shared = {key: value for key, value in self._shared.items() if key in active_counts}
        return prepared

    @torch.no_grad()
    def _prepare_group(self, positive_batches, position):
        count = len(positive_batches[position])
        # Conservative scratch estimate; one individual large batch is unavoidable.
        bytes_per_edge = 128 + 33 * self.rate + (96 if self.negative_sampling == 'conditional_unique' else 0)
        maximum = max(1, self._scratch_limit // max(1, count * bytes_per_edge))
        groups = 1
        while (groups < min(self.group_size, maximum) and position + groups < len(positive_batches)
               and len(positive_batches[position + groups]) == count):
            groups += 1
        workspace = self._workspace(groups, count)
        selected = positive_batches[position:position + groups]
        if self.negative_sampling != 'batch_permutation':
            if selected[0].device == workspace.edges.device:
                torch.stack(selected, out=workspace.edges)
            else:
                workspace.edges.copy_(torch.stack(selected))
        destinations, valid = workspace.sample(self.generator)
        data, blocks = self._outputs(position, groups, count)
        data['destination_rows'][:, count:].copy_(destinations.reshape(groups, -1))
        data['negative_valid'].copy_(valid)
        torch.sum(data['negative_valid'], dim=(1, 2), dtype=torch.float32, out=data['valid_count'])
        data['valid_count'].mul_(self.rate).add_(count)
        data['no_candidate_count'].copy_((~valid[:, :, 0]).sum(dim=1))
        if self.diagnostics:
            for positive, block in zip(selected, blocks):
                edges = positive.to(self.device)
                pair_keys = (edges[:, 0].repeat_interleave(self.rate) * (edges.max() + 1) +
                             edges[block['destination_rows'][count:], 1])
                pair_keys.view(count, self.rate).masked_fill_(~block['negative_valid'], -1)
                ordered = pair_keys.sort().values
                distinct = ordered >= 0
                distinct[1:] &= ordered[1:] != ordered[:-1]
                block['unique_negative_count'].copy_(distinct.sum())
        return groups, blocks


class EdgeSampler:
    """Consume exact integer edge repeats through per-round schedules."""

    def __init__(self, graph, n_epochs, *, graph_epochs=None, random_state=0):
        if isinstance(n_epochs, bool) or not isinstance(n_epochs, int) or n_epochs < 1:
            raise ValueError('n_epochs must be a positive integer.')
        if graph_epochs is not None and (isinstance(graph_epochs, bool) or
                not isinstance(graph_epochs, int) or graph_epochs < 1):
            raise ValueError('graph_epochs must be None or a positive integer.')
        self.graph_epochs = n_epochs if graph_epochs is None else graph_epochs
        self.n_epochs = n_epochs
        from .graph import as_sparse_graph
        graph = as_sparse_graph(graph)
        if not graph._nnz():
            raise ValueError('UMAP graph contains no training edges.')
        weights = graph.values().float()
        rows, cols = graph.indices()
        non_self = rows != cols
        if not non_self.any():
            raise ValueError('UMAP graph contains no sampled positive edges.')
        max_weight = weights[non_self].max()
        if not torch.isfinite(max_weight) or max_weight <= 0:
            raise ValueError('UMAP graph contains no positive off-diagonal edges.')
        keep = non_self & (weights >= max_weight / self.graph_epochs)
        scaled = weights[keep] if max_weight == 1.0 else (weights[keep] / max_weight)
        counts = (scaled * self.graph_epochs).to(torch.long)
        nonzero = counts > 0
        self.positive_edges = torch.stack((rows[keep], cols[keep]), dim=1)[nonzero]
        self.repeat_counts = counts[nonzero]
        if not len(self.positive_edges):
            raise ValueError('UMAP graph contains no sampled positive edges.')
        self.total_positive_samples = int(self.repeat_counts.sum())
        phase_generator = torch.Generator(device=weights.device)
        if random_state is None:
            phase_generator.seed()
        else:
            phase_generator.manual_seed((int(random_state) + 2) % (2**64))
        self._schedule_phases = torch.randint(n_epochs, self.repeat_counts.shape, generator=phase_generator, device=weights.device)
        self._schedule_base = self.repeat_counts // n_epochs
        self._schedule_remainders = self.repeat_counts % n_epochs
        accumulator = self._schedule_phases.clone()
        base_count = int(self._schedule_base.sum())
        round_counts = torch.empty(n_epochs, dtype=torch.long, device=weights.device)
        for epoch in range(n_epochs):
            accumulator.add_(self._schedule_remainders)
            round_counts[epoch] = base_count + (accumulator >= n_epochs).sum()
            accumulator.remainder_(n_epochs)
        self.samples_per_epoch = tuple(round_counts.tolist())
        self.probabilities = self.repeat_counts.to(torch.float32) / self.total_positive_samples

    def for_training(self):
        """Share immutable schedules with independent device scratch."""
        sampler = copy(self)
        sampler.__dict__.pop('_tensor_device', None)
        return sampler

    def sample_positive_edges(self, *, generator, device=None, epoch=0):
        """Expand and shuffle only the occurrences scheduled for this round.

        All rounds together contain each edge exactly repeat_counts times.
        Fixed phases determine counts; only shuffling consumes the generator.
        """
        if isinstance(epoch, bool) or not isinstance(epoch, int) or not 0 <= epoch < len(self.samples_per_epoch):
            raise ValueError('epoch must be an integer within the training budget.')
        device = self.positive_edges.device if device is None else torch.device(device)
        if getattr(self, '_tensor_device', None) != device:
            self._tensor_edges = self.positive_edges.to(device)
            self._tensor_device = device
            self._device_schedule = tuple(value.to(device) for value in (
                self._schedule_phases, self._schedule_base, self._schedule_remainders))
            self._schedule_accumulator = torch.empty_like(self._device_schedule[0])
            self._schedule_counts = torch.empty_like(self._device_schedule[0])
            self._schedule_active = torch.empty_like(self._device_schedule[0], dtype=torch.bool)
        phases, base, remainders = self._device_schedule
        accumulator = self._schedule_accumulator
        torch.mul(remainders, epoch, out=accumulator)
        accumulator.add_(phases).remainder_(self.n_epochs).add_(remainders)
        torch.ge(accumulator, self.n_epochs, out=self._schedule_active)
        torch.add(base, self._schedule_active, out=self._schedule_counts)
        # Only this round's occurrences are expanded, including multiplicity
        # greater than one when graph_epochs exceeds n_epochs.
        ids = torch.repeat_interleave(self._schedule_counts, output_size=self.samples_per_epoch[epoch])
        permutation = torch.randperm(len(ids), generator=generator, device=generator.device)
        ids = ids[permutation.to(device)]
        return self._tensor_edges[ids]

    def iter_positive_batches(self, batch_size, *, generator, device=None, epoch=0):
        yield from self.sample_positive_edges(generator=generator, device=device, epoch=epoch).split(batch_size)

    @staticmethod
    @torch.no_grad()
    def sample_negative_rows(positive_edges, generator, rate=5, *,
                             negative_sampling='conditional_unique'):
        """Sample negative destination rows using the selected batch-local distribution.

        The default samples uniformly over unique destination IDs. Select
        batch_permutation to shuffle repeated rows without endpoint exclusions.
        Empty candidate rows produce masked placeholders, never a rejection loop.
        Sorted destination IDs form at most two forbidden intervals per source.
        Sample ranks in the remaining unique destinations and skip those intervals:
        O(B log B + B*rate) work and O(B + B*rate) storage, with no B-by-B matrix.
        """
        if isinstance(rate, bool) or not isinstance(rate, int) or rate < 1:
            raise ValueError('negative sample rate must be a positive integer.')
        validate_negative_sampling(negative_sampling)
        edges = positive_edges.to(generator.device)
        count = len(edges)
        if not count:
            return (torch.empty(0, dtype=torch.long, device=positive_edges.device),
                    torch.empty(0, dtype=torch.bool, device=positive_edges.device))
        if negative_sampling == 'batch_permutation':
            workspace = _PermutationWorkspace(1, count, rate, generator.device)
        else:
            workspace = _NegativeWorkspace(1, count, rate, generator.device)
            workspace.edges[0].copy_(edges)
        destinations, valid = workspace.sample(generator)
        return (destinations.flatten().to(positive_edges.device),
                valid.expand_as(destinations).reshape(-1).to(positive_edges.device))

    @staticmethod
    def sample_negative_edges(positive_edges, generator, rate=5, *,
                              negative_sampling='conditional_unique'):
        """Return valid negative pairs from the selected batch destination sampler."""
        sources = positive_edges[:, 0].repeat_interleave(rate)
        rows, valid = EdgeSampler.sample_negative_rows(positive_edges, generator, rate=rate,
                                                      negative_sampling=negative_sampling)
        targets = positive_edges[rows, 1]
        return torch.stack((sources[valid], targets[valid]), dim=1)
