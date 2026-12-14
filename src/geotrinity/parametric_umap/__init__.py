# Vendored from https://github.com/fcarli/parametric_umap/tree/main/parametric_umap
# Upstream commit: 8edcbe3e7bfea442ff9bf7ff39738943dc31e1c6
# Local adaptations are documented in UPSTREAM.md; BSD-3-Clause, see LICENSE.
"""Parametric UMAP: A parametric implementation of UMAP for dimensionality reduction.

This package provides a parametric implementation of UMAP (Uniform Manifold Approximation and Projection)
that learns a neural network to perform dimensionality reduction. The model can transform new data points
without having to recompute the entire embedding.

Main Features:
    - Neural network-based implementation of UMAP
    - Fast transformation of new data points
    - Support for batch processing
    - GPU acceleration
    - Optional batch normalization and dropout
    - Flexible architecture configuration

Example:
    >>> from geotrinity.parametric_umap import ParametricUMAP
    >>> import torch
    >>> X = torch.randn(100, 10)
    >>> model = ParametricUMAP(n_components=2)
    >>> embedding = model.fit_transform(X)

"""

from .model import find_ab_params
from .parametric_umap import ParametricUMAP
from .graph import clear_graph_cache

__version__ = "0.1.1"
__all__ = ["ParametricUMAP", "find_ab_params", "clear_graph_cache"]
