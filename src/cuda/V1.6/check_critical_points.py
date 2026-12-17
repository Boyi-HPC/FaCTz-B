#!/usr/bin/env python3
"""Independent critical-point check of a decompressed 2D vector field (needs numpy).

    check_critical_points.py original_U original_V decompressed_U decompressed_V r1 r2

Unlike factz_verify_cpszg_2d this script does not use FTK and does not skip the border cells. Every
triangle of the mesh (two per grid cell, split along the same diagonal as the verifier) is put into one
of these states by the signs of the three 2x2 determinants of its vertex vectors:

  - a zero of the linearly interpolated field strictly inside the triangle (all three determinants have
    the same strict sign), classified by the eigenvalues of the Jacobian (saddle, attracting, repelling,
    attracting focus, repelling focus, centre, degenerate);
  - a zero on an edge of the triangle (exactly one determinant is zero and the other two have the same
    strict sign), classified by the Jacobian of this triangle in the same way;
  - no critical point (everything else, including a triangle with a vertex where both components are
    zero and a triangle whose three vertex vectors are parallel).

The products of two float32 values are exact in float64 and a correctly rounded difference has the right
sign, so the states are evaluated exactly. The script reports, for the whole domain and for the interior
domain the verifier uses, how many triangles change their state between the original and the
decompressed field. Exit code 0 if no triangle of the whole domain changes, 2 otherwise.

Differences from factz_verify_cpszg_2d on the triangles both look at. The verifier solves for the
barycentric coordinates of the zero in floating point and accepts a coordinate in [0, 1). For a zero that
lies exactly on an edge its answer therefore depends on rounding (a coordinate of 0 can come out as
-3e-17), and for vertex vectors of very different magnitudes it can report a zero where none exists
(for example in a field whose components are all positive). Here the states are exact; a zero on an edge
is its own state, and gaining, losing, moving or retyping one is counted as a change. The verifier
reports an exact centre (zero trace) as a focus, because FTK's eigenvalue solver does not return an
exactly zero real part; here it is its own type, so a centre that becomes a focus is a type mismatch for
this script only. On fields without zeros on edges, without centres and without extreme ranges of
magnitude the two tools give the same counts.
"""
import sys

import numpy as np

EDGE = 10  # state of a zero on an edge = EDGE + type
TYPES = ["saddle", "attracting", "repelling", "attracting focus", "repelling focus", "centre", "degenerate"]


def triangles(u, v):
    """Vertex values of all triangles, shape (2, r1-1, r2-1, 3): [0] lower (a, b, c), [1] upper (a, d, c)."""
    a = (u[:-1, :-1], v[:-1, :-1])
    b = (u[1:, :-1], v[1:, :-1])
    c = (u[1:, 1:], v[1:, 1:])
    d = (u[:-1, 1:], v[:-1, 1:])
    tu = np.stack([np.stack([a[0], b[0], c[0]], -1), np.stack([a[0], d[0], c[0]], -1)])
    tv = np.stack([np.stack([a[1], b[1], c[1]], -1), np.stack([a[1], d[1], c[1]], -1)])
    return tu, tv


def classify(u, v):
    """State of every triangle: 0 = no critical point, 1..7 = type of a zero strictly inside (see TYPES),
    11..17 = EDGE + type of a zero on an edge. A triangle with a non-finite vertex has state 0."""
    u = u.astype(np.float64)
    v = v.astype(np.float64)
    tu, tv = triangles(u, v)
    with np.errstate(invalid="ignore", over="ignore"):
        d0 = tu[..., 1] * tv[..., 2] - tu[..., 2] * tv[..., 1]
        d1 = tu[..., 2] * tv[..., 0] - tu[..., 0] * tv[..., 2]
        d2 = tu[..., 0] * tv[..., 1] - tu[..., 1] * tv[..., 0]
        finite = np.isfinite(tu).all(-1) & np.isfinite(tv).all(-1)
        pos = (d0 > 0).astype(np.int8) + (d1 > 0) + (d2 > 0)
        neg = (d0 < 0).astype(np.int8) + (d1 < 0) + (d2 < 0)
        has = ((pos == 3) | (neg == 3)) & finite
        # Exactly one determinant is zero: two vertex vectors are parallel and neither is zero. The origin
        # lies between them, i.e. on their edge, exactly when the other two determinants have the same sign.
        edge = (((pos == 2) & (neg == 0)) | ((neg == 2) & (pos == 0))) & finite

        # Jacobian of the linear field. Lower triangle: (0,0) (1,0) (1,1) in (row, column); upper: (0,0) (0,1) (1,1).
        # With p = value at vertex k: lower d/drow = p1 - p0, d/dcol = p2 - p1; upper d/dcol = p1 - p0, d/drow = p2 - p1.
        out = np.zeros(has.shape, np.uint8)
        for t in (0, 1):
            if t == 0:
                ur, uc = tu[t][..., 1] - tu[t][..., 0], tu[t][..., 2] - tu[t][..., 1]
                vr, vc = tv[t][..., 1] - tv[t][..., 0], tv[t][..., 2] - tv[t][..., 1]
            else:
                uc, ur = tu[t][..., 1] - tu[t][..., 0], tu[t][..., 2] - tu[t][..., 1]
                vc, vr = tv[t][..., 1] - tv[t][..., 0], tv[t][..., 2] - tv[t][..., 1]
            # Same convention as the verifier: x runs along the columns, y along the rows, U is the x component.
            # Jacobian [[dU/dx, dU/dy], [dV/dx, dV/dy]] = [[uc, ur], [vc, vr]].
            trace = uc + vr
            det = uc * vr - ur * vc
            disc = trace * trace - 4.0 * det
            kind = np.full(trace.shape, 7, np.uint8)
            real = disc >= 0
            kind[real & (det < 0)] = 1
            kind[real & (det > 0) & (trace < 0)] = 2
            kind[real & (det > 0) & (trace > 0)] = 3
            kind[~real & (trace < 0)] = 4
            kind[~real & (trace > 0)] = 5
            kind[~real & (trace == 0)] = 6
            out[t] = np.where(has[t], kind, np.where(edge[t], EDGE + kind, 0))
    return out


def compare(a, b):
    """Counts of one comparison: original, decompressed, false positive, false negative, type mismatch."""
    present_a, present_b = a > 0, b > 0
    return {"original": int(present_a.sum()), "decompressed": int(present_b.sum()),
            "fp": int((~present_a & present_b).sum()), "fn": int((present_a & ~present_b).sum()),
            "type": int((present_a & present_b & (a != b)).sum())}


def interior(a):
    """The triangles factz_verify_cpszg_2d visits: cells (i, j) with 1 <= i < r1 - 2 and 1 <= j < r2 - 2."""
    r1, r2 = a.shape[1] + 1, a.shape[2] + 1
    return a[:, 1:max(r1 - 2, 1), 1:max(r2 - 2, 1)]


def report(name, a, b):
    c = compare(a, b)
    print("  %-34s triangles=%d  original=%d  decompressed=%d  FP=%d  FN=%d  type_mismatch=%d" % (
        name, a.size, c["original"], c["decompressed"], c["fp"], c["fn"], c["type"]))
    return c["fp"] + c["fn"] + c["type"]


def main():
    if len(sys.argv) != 7:
        sys.exit(__doc__)
    r1, r2 = int(sys.argv[5]), int(sys.argv[6])
    fields = [np.fromfile(p, dtype=np.float32) for p in sys.argv[1:5]]
    if r1 < 2 or r2 < 2 or any(f.size != r1 * r2 for f in fields):
        sys.exit("every field must hold r1 * r2 float32 values, with r1 >= 2 and r2 >= 2")
    ou, ov, du, dv = (f.reshape(r1, r2) for f in fields)
    a, b = classify(ou, ov), classify(du, dv)
    print("Sign-of-determinant critical-point check (%d x %d):" % (r1, r2))
    bad = report("whole domain", a, b)
    report("interior domain of the verifier", interior(a), interior(b))
    counts = ["%s=%d" % (TYPES[k - 1], int((a == k).sum())) for k in range(1, 8) if (a == k).any()]
    if (a > EDGE).any():
        counts.append("zero on an edge=%d" % int((a > EDGE).sum()))
    print("  types in the original (whole domain): " + (", ".join(counts) or "no critical point"))
    print("  result: %s" % ("PASS" if bad == 0 else "FAIL"))
    sys.exit(0 if bad == 0 else 2)


if __name__ == "__main__":
    main()
