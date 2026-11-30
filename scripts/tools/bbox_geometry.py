"""
scripts/tools/bbox_geometry.py

Shared, ordering-agnostic 3D bounding-box geometry helpers used by
validate_annotations.py and visualize_annotations.py.

We deliberately do NOT assume a fixed CARLA BoundingBox.get_world_vertices()
vertex index ordering (e.g. the classic PythonAPI example's [0,1,3,2,...]
edge list). Instead, the box's 3 orthogonal axes are recovered directly from
the 8 stored vertices via SVD of the centered point cloud, vertices are
classified onto the +/-/+/- corner of those axes, and edges are derived from
that sign pattern (two corners are connected iff they differ along exactly
one axis). This works regardless of what index order the annotation pipeline
happened to store vertices in, and it comes from the actual data rather than
a guess.
"""

import numpy as np

# Cube corners in +/-1 sign space, connected iff they differ in exactly one
# axis. This is topology, not an index-into-vertices assumption.
_SIGN_CORNERS = [
    (sx, sy, sz)
    for sx in (-1, 1)
    for sy in (-1, 1)
    for sz in (-1, 1)
]


class BoxGeometryError(ValueError):
    pass


def local_box_axes(vertices):
    """
    Given 8x3 vertices (any order), recover the box centroid, its 3
    orthonormal principal axes (rows of a 3x3 matrix), and the projected
    per-axis extents (half-lengths).

    Returns
    -------
    centroid : (3,) ndarray
    axes : (3,3) ndarray, each row is a unit axis direction
    extents : (3,) ndarray, half-length along each axis (>= 0)
    proj : (8,3) ndarray, vertex coordinates in the local axis frame
    """

    v = np.asarray(vertices, dtype=np.float64)

    if v.shape != (8, 3):
        raise BoxGeometryError(f"Expected 8x3 vertices, got {v.shape}")

    if not np.all(np.isfinite(v)):
        raise BoxGeometryError("Non-finite vertex coordinates")

    centroid = v.mean(axis=0)
    centered = v - centroid

    try:
        _, _, vt = np.linalg.svd(centered)
    except np.linalg.LinAlgError as exc:
        raise BoxGeometryError(f"SVD failed: {exc}") from exc

    axes = vt  # 3x3, rows are principal directions

    proj = centered @ axes.T  # 8x3

    extents = np.abs(proj).max(axis=0)

    return centroid, axes, extents, proj


def derive_edges_from_vertices(vertices, tol_ratio=1e-4):
    """
    Derive the 12 cuboid edges from 8 vertices without assuming vertex order.

    This implementation avoids PCA/SVD axis ambiguity for boxes with equal or
    near-equal side lengths (e.g. pedestrian bbox where length ~= width).

    Strategy:
      1. Try each vertex as an origin corner.
      2. Try every combination of 3 other vertices as candidate edge endpoints.
      3. The three vectors must be linearly independent.
      4. Their subset sums must reproduce all 8 input vertices.
      5. Once a valid basis is found, derive the 12 cuboid edges from bit-space.
    """

    v = np.asarray(vertices, dtype=np.float64)

    if v.shape != (8, 3):
        raise BoxGeometryError(f"Expected 8x3 vertices, got {v.shape}")

    if not np.all(np.isfinite(v)):
        raise BoxGeometryError("Non-finite vertex coordinates")

    scale = np.max(np.linalg.norm(v - v.mean(axis=0), axis=1))

    if scale <= 1e-12:
        raise BoxGeometryError("Degenerate box: all vertices coincide")

    tol = max(1e-8, tol_ratio * scale)

    from itertools import combinations

    # Bit-space cube corners.
    bits = [
        (0, 0, 0),
        (0, 0, 1),
        (0, 1, 0),
        (0, 1, 1),
        (1, 0, 0),
        (1, 0, 1),
        (1, 1, 0),
        (1, 1, 1),
    ]

    for origin_idx in range(8):
        p0 = v[origin_idx]

        others = [i for i in range(8) if i != origin_idx]

        for i, j, k in combinations(others, 3):
            a = v[i] - p0
            b = v[j] - p0
            c = v[k] - p0

            basis = np.stack([a, b, c], axis=1)

            # Must span 3D.
            if abs(np.linalg.det(basis)) <= tol ** 3:
                continue

            # A proper rectangular cuboid must have mutually orthogonal edges.
            la = np.linalg.norm(a)
            lb = np.linalg.norm(b)
            lc = np.linalg.norm(c)

            if min(la, lb, lc) <= tol:
                continue

            ortho_tol = 1e-4

            if abs(np.dot(a, b)) > ortho_tol * la * lb:
                continue
            if abs(np.dot(a, c)) > ortho_tol * la * lc:
                continue
            if abs(np.dot(b, c)) > ortho_tol * lb * lc:
                continue

            predicted = []

            for bx, by, bz in bits:
                p = p0 + bx * a + by * b + bz * c
                predicted.append(p)

            predicted = np.asarray(predicted)

            # Match each predicted corner to one unique input vertex.
            mapping = {}
            used = set()
            valid_solution = True

            for bit_idx, p in enumerate(predicted):
                dists = np.linalg.norm(v - p, axis=1)
                order = np.argsort(dists)

                matched = None

                for idx in order:
                    idx = int(idx)

                    if idx in used:
                        continue

                    if dists[idx] <= tol:
                        matched = idx
                        break

                if matched is None:
                    valid_solution = False
                    break

                mapping[bits[bit_idx]] = matched
                used.add(matched)

            if not valid_solution or len(used) != 8:
                continue

            edges = []

            for a_idx in range(len(bits)):
                for b_idx in range(a_idx + 1, len(bits)):
                    ba = bits[a_idx]
                    bb = bits[b_idx]

                    diff = sum(
                        int(ba[d] != bb[d])
                        for d in range(3)
                    )

                    if diff == 1:
                        edges.append(
                            (
                                mapping[ba],
                                mapping[bb],
                            )
                        )

            if len(edges) != 12:
                continue

            extents = np.array(
                [la, lb, lc],
                dtype=np.float64,
            ) / 2.0

            return edges, extents

    raise BoxGeometryError(
        "Could not reconstruct a valid rectangular cuboid "
        "from the 8 supplied vertices"
    )