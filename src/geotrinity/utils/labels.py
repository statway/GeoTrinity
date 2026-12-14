import torch
from torch import Tensor


def assign_cluster_labels(cluster_labels: Tensor, true_labels: Tensor, n_clusters: int,
                          *, label_type: str = "discrete") -> Tensor:
    """Aggregate nonempty clusters in ascending ID order: mode or continuous mean.

    Empty clusters have no label and are omitted; callers must filter the
    matching coordinates using the same occupied cluster IDs.
    """
    if label_type not in {"discrete", "continuous"}:
        raise ValueError("label_type must be discrete or continuous.")
    if cluster_labels.ndim != 1 or true_labels.ndim != 1 or len(cluster_labels) != len(true_labels):
        raise ValueError("Cluster assignments and labels must be aligned 1D tensors.")
    if cluster_labels.is_floating_point() or cluster_labels.is_complex() or cluster_labels.dtype == torch.bool:
        raise TypeError("Cluster assignments must have integer dtype.")
    if isinstance(n_clusters, bool) or not isinstance(n_clusters, int) or n_clusters < 1:
        raise ValueError("n_clusters must be a positive integer.")
    if ((cluster_labels < 0) | (cluster_labels >= n_clusters)).any():
        raise ValueError("Cluster assignments must be in [0, n_clusters).")
    if label_type == "continuous" and not true_labels.is_floating_point():
        true_labels = true_labels.float()
    assignments = cluster_labels.to(device=true_labels.device, dtype=torch.long)
    if assignments.numel() == 0:
        return true_labels.new_empty(0)
    unique_clusters, inverse = torch.unique(assignments, sorted=True, return_inverse=True)
    n_occupied = unique_clusters.numel()
    if label_type == "continuous":
        sums = torch.zeros(n_occupied, dtype=torch.float64, device=true_labels.device)
        sums.scatter_add_(0, inverse, true_labels.to(torch.float64))
        counts = torch.bincount(inverse, minlength=n_occupied).to(torch.float64)
        return (sums / counts).to(dtype=true_labels.dtype)

    unique_labels, label_inv = torch.unique(true_labels, sorted=True, return_inverse=True)
    n_unique_labels = unique_labels.numel()
    pair_keys = inverse * n_unique_labels + label_inv
    uniq_keys, pair_counts = torch.unique(pair_keys, sorted=True, return_counts=True)
    key_clusters = torch.div(uniq_keys, n_unique_labels, rounding_mode="floor")
    key_label_ids = uniq_keys - key_clusters * n_unique_labels
    max_counts = torch.zeros(n_occupied, dtype=pair_counts.dtype, device=true_labels.device)
    max_counts.scatter_reduce_(0, key_clusters, pair_counts, reduce="amax", include_self=False)
    is_mode = pair_counts == max_counts[key_clusters]
    mode_clusters = key_clusters[is_mode]
    mode_labels = key_label_ids[is_mode]
    first_mask = torch.ones(mode_clusters.numel(), dtype=torch.bool, device=mode_clusters.device)
    if mode_clusters.numel() > 1:
        first_mask[1:] = mode_clusters[1:] != mode_clusters[:-1]
    return unique_labels[mode_labels[first_mask]]


def detect_label_type(labels: Tensor, threshold: int = 100) -> str:
    """
    Automatically detect label type based on number of unique values.

    Parameters
    ----------
    labels : Tensor
        Input labels
    threshold : int
        Unique value count threshold; fewer than this are treated as discrete

    Returns
    -------
    label_type : str
        "discrete" or "continuous"
    """
    n_unique = len(torch.unique(labels))
    return "discrete" if n_unique <= threshold else "continuous"


def normalize_labels(
    labels: Tensor,
    label_type: str = "auto",
    threshold: int = 100,
    *,
    label_map: dict | None = None,
    normalization: dict[str, float] | None = None,
) -> tuple[Tensor, dict]:
    """
    Normalize labels based on their type.

    Parameters
    ----------
    labels : Tensor
        Input labels
    label_type : str
        "auto", "discrete", or "continuous"
    threshold : int
        Threshold for auto-detection
    label_map : dict or None
        Reuse a discrete mapping returned by this function. Existing IDs stay
        fixed; unseen categories receive new IDs. The supplied map is not mutated.
    normalization : dict or None
        Fixed continuous min/max from the training labels. Values are not clipped.

    Returns
    -------
    normalized_labels : Tensor
        Processed labels
    metadata : dict
        Label metadata including type, mapping, etc.
    """
    if not isinstance(labels, Tensor) or labels.numel() == 0 or labels.is_complex():
        raise ValueError("Labels must be a nonempty real Tensor.")
    if not torch.isfinite(labels).all():
        raise ValueError("Labels must contain only finite values.")
    if label_type not in {"auto", "discrete", "continuous"}:
        raise ValueError("label_type must be auto, discrete, or continuous.")
    if label_type == "auto":
        label_type = "discrete" if label_map is not None else detect_label_type(labels, threshold)

    metadata = {
        "type": label_type,
        "original_min": float(labels.min()),
        "original_max": float(labels.max()),
        "n_unique": len(torch.unique(labels)),
    }

    if label_type == "discrete":
        unique_labels = torch.unique(labels, sorted=True)
        label_map = {} if label_map is None else dict(label_map)
        for value in unique_labels.tolist():
            if value not in label_map:
                label_map[value] = len(label_map)

        normalized = torch.zeros_like(labels, dtype=torch.long)
        for old_val, new_val in label_map.items():
            normalized[labels == old_val] = new_val

        metadata["label_map"] = label_map
        metadata["inverse_map"] = {v: k for k, v in label_map.items()}
        metadata["n_classes"] = len(label_map)

    else:  # continuous
        min_val = float(labels.min()) if normalization is None else normalization["min"]
        max_val = float(labels.max()) if normalization is None else normalization["max"]
        if not torch.isfinite(torch.tensor([min_val, max_val], dtype=torch.float64)).all() or max_val < min_val:
            raise ValueError("Continuous label bounds must be finite and ordered.")

        if max_val > min_val:
            normalized = (labels - min_val) / (max_val - min_val)
        else:
            normalized = torch.zeros_like(labels, dtype=torch.float32)

        normalized = normalized.float()
        metadata["normalization"] = {"min": float(min_val), "max": float(max_val)}

    return normalized, metadata


def denormalize_labels(normalized_labels: Tensor, metadata: dict) -> Tensor:
    """
    Restore normalized labels to original values.

    Parameters
    ----------
    normalized_labels : Tensor
        Normalized labels
    metadata : dict
        Metadata from normalize_labels()

    Returns
    -------
    original_labels : Tensor
        Original label values
    """
    if metadata["type"] == "discrete":
        inverse_map = metadata.get("inverse_map")
        if not inverse_map:
            return normalized_labels
        original_dtype = torch.as_tensor(list(inverse_map.values())).dtype
        original = torch.zeros_like(normalized_labels, dtype=original_dtype)
        for new_val, old_val in inverse_map.items():
            original[normalized_labels == new_val] = old_val
        return original
    else:  # continuous
        norm_info = metadata.get("normalization")
        if norm_info is None:
            return normalized_labels
        min_val = norm_info["min"]
        max_val = norm_info["max"]
        target_dtype = (
            torch.float64 if normalized_labels.dtype == torch.float64 else torch.float32
        )
        return (normalized_labels.double() * (max_val - min_val) + min_val).to(dtype=target_dtype)
