"""Project known and query embeddings into a stable three-dimensional PCA space."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np


def projection_notice(identity_count: int, pca_rank: int) -> str | None:
    """Return user-facing guidance when there is too little data for full 3D PCA."""
    if identity_count == 0:
        return "No player embeddings are available. Add valid train-split images and a dataset manifest."
    if pca_rank == 0:
        return (
            "A 3D projection needs at least two distinct player embeddings. "
            "Available identities are shown without a meaningful projection."
        )
    if pca_rank < 3:
        return (
            f"Only {pca_rank} distinct PCA dimension(s) are available; "
            "the remaining axes are padded because the gallery is small or similar."
        )
    return None


def project_embeddings_3d(
    known_faces: Mapping[str, np.ndarray],
    query_faces: Sequence[tuple[str, np.ndarray]] | None = None,
) -> tuple[list[str], np.ndarray, np.ndarray, int]:
    """Return labels, 3D known/query coordinates, and the effective PCA rank."""
    names = sorted(known_faces)
    queries = query_faces or ()
    query_count = len(queries)
    if not names:
        return names, np.empty((0, 3)), np.zeros((query_count, 3)), 0

    vectors = [np.asarray(known_faces[name], dtype=np.float32).reshape(-1) for name in names]
    dimension = vectors[0].size
    if dimension == 0 or any(vector.size != dimension for vector in vectors):
        raise ValueError("Known face embeddings must have the same nonzero dimension.")

    matrix = np.stack(vectors)
    mean = matrix.mean(axis=0, keepdims=True)
    centered = matrix - mean

    query_matrix = np.empty((0, dimension), dtype=np.float32)
    if queries:
        query_matrix = np.stack(
            [np.asarray(vector, dtype=np.float32).reshape(-1) for _, vector in queries]
        )
        if query_matrix.shape[1] != dimension:
            raise ValueError("Query and known face embeddings must have the same dimension.")

    if len(names) < 2:
        return names, np.zeros((len(names), 3)), np.zeros((query_count, 3)), 0

    _, singular_values, vt = np.linalg.svd(centered, full_matrices=False)
    if singular_values.size == 0 or singular_values[0] == 0:
        return names, np.zeros((len(names), 3)), np.zeros((query_count, 3)), 0

    tolerance = np.finfo(np.float32).eps * max(centered.shape) * singular_values[0]
    rank = min(3, int(np.count_nonzero(singular_values > tolerance)))
    if rank == 0:
        return names, np.zeros((len(names), 3)), np.zeros((query_count, 3)), 0

    basis = vt[:rank].T
    known_coords = np.zeros((len(names), 3), dtype=np.float32)
    known_coords[:, :rank] = centered @ basis
    query_coords = np.zeros((query_count, 3), dtype=np.float32)
    if query_count:
        query_coords[:, :rank] = (query_matrix - mean) @ basis
    return names, known_coords, query_coords, rank
