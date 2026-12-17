#!/usr/bin/env python3
"""Edge-case round trips of V1.6 on synthetic and real fields (needs numpy). Prints a Markdown report.

    robustness_tests.py BIN_DIR WORK_DIR [--ocean U V] [--tau U V] [--tau-cleared U V] [--jobs N]

Every case is compressed, decompressed and checked for tile sizes 8, 16 and 32 with
  - factz_check_flcpsz_2d: every point against the bound of its tile,
  - factz_verify_cpszg_2d: the repository's FTK-based critical-point verifier,
  - the exact sign-of-determinant check of check_critical_points.py over the whole domain.
A case that does not pass one of the two critical-point checks is also run through V1.5 (ANS codec,
decoded by decpszg_2d_v1_5_r512) when those programs are in BIN_DIR, to show whether the behaviour comes
from the part of the pipeline that V1.6 shares with V1.5. Invalid arguments and damaged files are tested
separately: a clear error is expected, a crash is a failure.

Exit code 0 if every valid input passes the bound check and no program crashes, 2 otherwise.
"""
import argparse
import concurrent.futures
import os
import re
import shutil
import struct
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check_critical_points as cpc  # noqa: E402

TILES = (8, 16, 32)
ARGS = None


def run(cmd, cwd=None, timeout=600):
    try:
        p = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
        return p.returncode, p.stdout.decode(errors="replace")
    except subprocess.TimeoutExpired:
        return -999, "TIMEOUT"


def exe(name):
    return os.path.join(ARGS.bin, name)


def write_field(path, a):
    np.ascontiguousarray(a, dtype=np.float32).tofile(path)


def parse_verifier(text):
    m = re.search(r"orig=(\d+)\s+decomp=(\d+)\s+matched=(\d+)\s+FP=(\d+)\s+FN=(\d+)\s+type_mismatch=(\d+)", text)
    return tuple(int(x) for x in m.groups()) if m else None


def exact(orig_state, du, dv):
    return cpc.compare(orig_state, cpc.classify(du, dv))


def v16_round_trip(d, r1, r2, eb, tile, ou, ov, orig_state):
    """One V1.6 round trip in directory d (which holds u.dat and v.dat). Returns a result dict."""
    res = {"tile": tile}
    rc, out = run([exe("cpszg_2d_v1_6"), "u.dat", "v.dat", str(r1), str(r2), repr(eb), str(tile)], cwd=d)
    res["rc_c"] = rc
    if rc != 0:
        res["msg"] = out.strip().splitlines()[-1] if out.strip() else ""
        return res
    tag = "t%d_eb%g" % (tile, eb)
    comp = os.path.join(d, tag + ".flcpsz")
    os.replace(os.path.join(d, "u.dat.flcpsz"), comp)
    res["bytes"] = os.path.getsize(comp)
    res["verbatim"] = sum(int(x) for x in re.findall(r"verbatim=(\d+)", out))
    rc, out = run([exe("decpszg_2d_v1_6"), tag + ".flcpsz", tag + "_u.out", tag + "_v.out"], cwd=d)
    res["rc_d"] = rc
    if rc != 0:
        res["msg"] = out.strip().splitlines()[-1] if out.strip() else ""
        return res
    rc, out = run([exe("factz_check_flcpsz_2d"), "u.dat", "v.dat", tag + ".flcpsz", tag + "_u.out", tag + "_v.out"], cwd=d)
    res["rc_b"] = rc
    res["over"] = sum(int(x) for x in re.findall(r"over bound=(\d+)", out))
    rc, out = run([exe("factz_verify_cpszg_2d"), "u.dat", "v.dat", tag + "_u.out", tag + "_v.out", str(r1), str(r2)], cwd=d)
    res["rc_v"] = rc
    res["ver"] = parse_verifier(out)
    du = np.fromfile(os.path.join(d, tag + "_u.out"), np.float32).reshape(r1, r2)
    dv = np.fromfile(os.path.join(d, tag + "_v.out"), np.float32).reshape(r1, r2)
    res["exact"] = exact(orig_state, du, dv)
    bad = ~np.isfinite(ou) | ~np.isfinite(ov)
    if bad.any():  # non-finite values must come back bit for bit
        res["nonfinite"] = int(bad.sum())
        res["nonfinite_changed"] = int(((ou.view(np.uint32) != du.view(np.uint32)) & ~np.isfinite(ou)).sum() +
                                       ((ov.view(np.uint32) != dv.view(np.uint32)) & ~np.isfinite(ov)).sum())
    if not ARGS.keep:
        for f in (tag + ".flcpsz", tag + "_u.out", tag + "_v.out"):
            os.remove(os.path.join(d, f))
    return res


def v15_round_trip(d, r1, r2, eb, orig_state):
    """V1.5 reference (ANS, 16x16 tiles, radius-512 decoder). Returns None if the programs are missing."""
    if not (os.path.exists(exe("cpszg_2d_v1_5")) and os.path.exists(exe("decpszg_2d_v1_5_r512"))):
        return None
    res = {}
    rc, out = run([exe("cpszg_2d_v1_5"), "u.dat", "v.dat", str(r1), str(r2), repr(eb), "ans"], cwd=d)
    res["rc_c"] = rc
    if rc != 0:
        return res
    for _ in range(3):
        rc, out = run([exe("decpszg_2d_v1_5_r512"), "u.dat.cucpsz", "v15_u.out", "v15_v.out", "ans"], cwd=d)
        if rc == 0:
            break
    res["rc_d"] = rc
    if rc != 0:
        res["msg"] = out.strip().splitlines()[0][:80] if out.strip() else ""
        return res
    rc, out = run([exe("factz_verify_cpszg_2d"), "u.dat", "v.dat", "v15_u.out", "v15_v.out", str(r1), str(r2)], cwd=d)
    res["rc_v"] = rc
    res["ver"] = parse_verifier(out)
    du = np.fromfile(os.path.join(d, "v15_u.out"), np.float32).reshape(r1, r2)
    dv = np.fromfile(os.path.join(d, "v15_v.out"), np.float32).reshape(r1, r2)
    res["exact"] = exact(orig_state, du, dv)
    if not ARGS.keep:
        for f in ("u.dat.cucpsz", "v15_u.out", "v15_v.out"):
            if os.path.exists(os.path.join(d, f)):
                os.remove(os.path.join(d, f))
    return res


def cp_failed(res):
    """True if a finished round trip does not pass one of the two critical-point checks."""
    if "exact" not in res:
        return False
    e = res["exact"]
    return res.get("rc_v") != 0 or e["fp"] + e["fn"] + e["type"] != 0


def do_case(case):
    name, u, v, ebs, tiles = case
    u = np.ascontiguousarray(u, dtype=np.float32)
    v = np.ascontiguousarray(v, dtype=np.float32)
    r1, r2 = u.shape
    d = os.path.join(ARGS.work, name)
    os.makedirs(d, exist_ok=True)
    write_field(os.path.join(d, "u.dat"), u)
    write_field(os.path.join(d, "v.dat"), v)
    rows = []
    orig_state = cpc.classify(u, v)
    for eb in ebs:
        runs = [v16_round_trip(d, r1, r2, eb, t, u, v, orig_state) for t in tiles]
        ref = v15_round_trip(d, r1, r2, eb, orig_state) if any(cp_failed(r) for r in runs) else None
        rows.append({"name": name, "r1": r1, "r2": r2, "eb": eb, "runs": runs, "v15": ref})
    if not ARGS.keep:
        shutil.rmtree(d, ignore_errors=True)
    return rows


# ----------------------------------------------------------------------------- synthetic fields

def grid(r1, r2):
    y, x = np.mgrid[0:r1, 0:r2].astype(np.float64)
    return x, y


def smooth(r1, r2, seed, amp=1.0):
    """A few products of sines per component: a smooth field with critical points."""
    rng = np.random.default_rng(seed)
    x, y = grid(r1, r2)
    out = []
    for _ in range(2):
        f = np.zeros((r1, r2))
        for _ in range(4):
            kx, ky = rng.uniform(0.05, 0.6, 2)
            p1, p2 = rng.uniform(0, 2 * np.pi, 2)
            f += rng.uniform(0.3, 1.0) * np.sin(kx * x + p1) * np.cos(ky * y + p2)
        out.append(amp * f)
    return out[0], out[1]


LINEAR = {  # U = a (x - x0) + b (y - y0), V = c (x - x0) + d (y - y0); x along the columns, y along the rows
    "source": (1, 0, 0, 1), "sink": (-1, 0, 0, -1), "saddle": (1, 0, 0, -1), "centre": (0, -1, 1, 0),
    "attracting_focus": (-0.25, -1, 1, -0.25), "repelling_focus": (0.25, -1, 1, 0.25),
}


def linear(r1, r2, kind, x0, y0, scale=1.0):
    a, b, c, d = LINEAR[kind]
    x, y = grid(r1, r2)
    return scale * (a * (x - x0) + b * (y - y0)), scale * (c * (x - x0) + d * (y - y0))


def build_cases():
    groups = []
    rng = np.random.default_rng(660)

    sizes = [(4, 4), (4, 5), (5, 4), (7, 9), (8, 8), (9, 9), (15, 17), (16, 16), (17, 33), (31, 33), (32, 32),
             (33, 31), (4, 500), (500, 4), (64, 64), (67, 101), (130, 200), (257, 259)]
    groups.append(("Sizes at and around block and tile limits (smooth field with critical points)", [
        ("size_%dx%d" % s, *smooth(s[0], s[1], 100 + i), (0.1,), TILES) for i, s in enumerate(sizes)]))

    cases = []
    r1, r2 = 64, 96
    su, sv = smooth(r1, r2, 7)
    z = np.zeros((r1, r2))
    cases.append(("all_zero", z, z, (0.1,), TILES))
    cases.append(("constant_nonzero", z + 1.5, z - 2.25, (0.1,), TILES))
    cases.append(("U_constant_V_smooth", z + 0.75, sv, (0.1,), TILES))
    cases.append(("U_zero_V_smooth", z, sv, (0.1,), TILES))
    u, v = su.copy(), sv.copy()
    m = rng.random((r1, r2)) < 0.01
    u[m] = 0; v[m] = 0
    cases.append(("land_isolated_points", u, v, (0.1,), TILES))
    u, v = su.copy(), sv.copy()
    u[:, ::7] = 0; v[:, ::7] = 0
    cases.append(("land_stripes_one_cell_wide", u, v, (0.1,), TILES))
    u, v = su.copy(), sv.copy()
    u[16:48, 32:64] = 0; v[16:48, 32:64] = 0
    cases.append(("land_whole_tiles", u, v, (0.1,), TILES))
    u, v = su.copy(), sv.copy()
    u[5:27, 11:50] = 0; v[5:27, 11:50] = 0
    cases.append(("land_unaligned_rectangle", u, v, (0.1,), TILES))
    for amp in (1.0, 1e5):
        u = amp * rng.uniform(-1, 1, (130, 200)); v = amp * rng.uniform(-1, 1, (130, 200))
        u[:, ::5] = 0
        cases.append(("U_zero_on_stripes_noise_amp%g" % amp, u, v, (0.1,), TILES))
    groups.append(("Constant fields, land and exact zeros in one component", cases))

    cases = []
    positions = [("interior", 20.3, 30.6), ("vertex_tile_corner", 16.0, 32.0), ("edge_tile_boundary", 15.5, 16.0),
                 ("cell_diagonal", 23.5, 40.5), ("last_cell", 62.4, 62.7), ("first_cell", 0.4, 0.3)]
    for kind in LINEAR:
        for pname, x0, y0 in positions:
            cases.append(("%s_%s" % (kind, pname), *linear(64, 64, kind, x0, y0), (0.1,), TILES))
        for scale in (1e-3, 1e3):
            cases.append(("%s_interior_scale%g" % (kind, scale), *linear(67, 101, kind, 20.3, 30.6, scale), (0.1,), TILES))
    groups.append(("One analytic critical point at chosen positions", cases))

    cases = []
    for amp in (1e-3, 1.0, 1e3):
        cases.append(("noise_uniform_amp%g" % amp, amp * rng.uniform(-1, 1, (130, 200)), amp * rng.uniform(-1, 1, (130, 200)), (0.1,), TILES))
    cases.append(("noise_normal", rng.normal(0, 1, (257, 259)), rng.normal(0, 1, (257, 259)), (0.1,), TILES))
    cases.append(("noise_integer_valued", rng.integers(-5, 6, (130, 200)).astype(float), rng.integers(-5, 6, (130, 200)).astype(float), (0.1,), TILES))
    cases.append(("noise_plus_minus_one", rng.choice([-1.0, 1.0], (130, 200)), rng.choice([-1.0, 1.0], (130, 200)), (0.1,), TILES))
    groups.append(("Random noise (very many critical points)", cases))

    cases = []
    r1, r2 = 67, 101
    su, sv = smooth(r1, r2, 11)
    lu = 10.0 ** rng.uniform(-20, 3, (r1, r2)); lv = 10.0 ** rng.uniform(-20, 3, (r1, r2))
    cases.append(("log_uniform_all_positive", lu, lv, (0.1,), TILES))
    cases.append(("log_uniform_random_signs", lu * rng.choice([-1.0, 1.0], (r1, r2)), lv * rng.choice([-1.0, 1.0], (r1, r2)), (0.1,), TILES))
    u, v = su.copy(), sv.copy()
    u[:, ::2] *= 1e-20; v[:, ::2] *= 1e-20
    u[:, 1::2] *= 1e3; v[:, 1::2] *= 1e3
    cases.append(("alternating_columns_1e-20_and_1e3", u, v, (0.1,), TILES))
    cases.append(("denormals", su * 1e-40, sv * 1e-40, (0.1,), TILES))
    u, v = su.copy(), sv.copy()
    m = rng.random((r1, r2)) < 0.05
    u[m] = -0.0
    m2 = rng.random((r1, r2)) < 0.02
    u[m2] = -0.0; v[m2] = -0.0
    cases.append(("negative_zeros", u, v, (0.1,), TILES))
    u, v = su.copy(), sv.copy()
    u[10, 10] = 3e38; v[40, 70] = -3e38
    cases.append(("two_values_near_float_max", u, v, (0.1,), TILES))
    cases.append(("smooth_scaled_1e30", su * 1e30, sv * 1e30, (0.1,), TILES))
    cases.append(("smooth_scaled_1e15", su * 1e15, sv * 1e15, (0.1,), TILES))
    groups.append(("Wide ranges of magnitude", cases))

    cases = []
    r1, r2 = 64, 64
    su, sv = smooth(r1, r2, 13)
    u, v = su.copy(), sv.copy()
    u[20:30, 5:25] = np.nan; v[20:30, 5:25] = np.nan
    cases.append(("nan_patch_both", u, v, (0.1,), TILES))
    u, v = su.copy(), sv.copy()
    u[40:50, 30:40] = np.inf
    cases.append(("inf_patch_U", u, v, (0.1,), TILES))
    u, v = su.copy(), sv.copy()
    m = rng.random((r1, r2)) < 0.02
    u[m] = np.nan
    m = rng.random((r1, r2)) < 0.02
    v[m] = -np.inf
    cases.append(("nan_and_inf_sprinkled", u, v, (0.1,), TILES))
    cases.append(("all_nan", su * np.nan, sv * np.nan, (0.1,), TILES))
    cases.append(("all_inf", su * 0 + np.inf, sv * 0 + np.inf, (0.1,), TILES))
    groups.append(("NaN and infinity", cases))

    su, sv = smooth(67, 101, 17)
    groups.append(("Very small and very large relative bounds", [
        ("smooth_bounds", su, sv, (1e-6, 1e-3, 0.999, 1.0, 10.0), TILES)]))
    return groups


def real_cases():
    groups = []
    if ARGS.ocean:
        u = np.fromfile(ARGS.ocean[0], np.float32).reshape(2400, 3600)
        v = np.fromfile(ARGS.ocean[1], np.float32).reshape(2400, 3600)
        cases = [("ocean", u, v, (0.001, 0.01, 0.05, 0.1, 0.2, 0.5, 1.0), (16,)),
                 ("ocean_tiles", u, v, (0.1,), (8, 32)),
                 ("ocean_crop_2397x3595", u[:2397, :3595], v[:2397, :3595], (0.1,), TILES),
                 ("ocean_crop_1001x1203", u[700:1701, 1500:2703], v[700:1701, 1500:2703], (0.1,), TILES),
                 ("ocean_crop_37x53", u[1200:1237, 1800:1853], v[1200:1237, 1800:1853], (0.1,), TILES)]
        for s in (1e6, 1e-6, 1e30):
            cases.append(("ocean_scaled_%g" % s, u * np.float32(s), v * np.float32(s), (0.1,), (16,)))
        groups.append(("Ocean (2400 x 3600)", cases))
    cases = []
    if ARGS.tau:
        u = np.fromfile(ARGS.tau[0], np.float32).reshape(1800, 3600)
        v = np.fromfile(ARGS.tau[1], np.float32).reshape(1800, 3600)
        cases.append(("taux_tauy_raw", u, v, (0.0001, 0.001, 0.01, 0.1), TILES))
        cases.append(("taux_tauy_raw_more_bounds", u, v, (0.05, 0.5), (16,)))
    if ARGS.tau_cleared:
        u = np.fromfile(ARGS.tau_cleared[0], np.float32).reshape(1800, 3600)
        v = np.fromfile(ARGS.tau_cleared[1], np.float32).reshape(1800, 3600)
        cases.append(("taux_tauy_cleared", u, v, (0.01, 0.1), (16,)))
    if cases:
        groups.append(("CESM-ATM TAUX / TAUY (1800 x 3600)", cases))
    return groups


# ----------------------------------------------------------------------------- report

def cell(runs, key):
    out = []
    for r in runs:
        if "rc_d" not in r or r.get("rc_d") != 0 or r.get("rc_c") != 0:
            out.append("no output")
        elif key == "bound":
            out.append("PASS" if r["rc_b"] == 0 else "FAIL (%d over)" % r["over"])
        elif key == "ver":
            v = r["ver"]
            out.append("n/a" if v is None else ("PASS" if r["rc_v"] == 0 else "FAIL (FP %d, FN %d, type %d)" % v[3:]))
        else:
            e = r["exact"]
            out.append("PASS" if e["fp"] + e["fn"] + e["type"] == 0 else "FAIL (FP %d, FN %d, type %d)" % (e["fp"], e["fn"], e["type"]))
    return out[0] if len(set(out)) == 1 else " / ".join(out)


def v15_cell(ref):
    if ref is None:
        return ""
    if ref.get("rc_c") != 0 or ref.get("rc_d") != 0:
        return "no output (%s)" % ref.get("msg", "compressor error")
    v, e = ref["ver"], ref["exact"]
    a = "n/a" if v is None else ("PASS" if ref["rc_v"] == 0 else "FAIL (FP %d, FN %d, type %d)" % v[3:])
    b = "PASS" if e["fp"] + e["fn"] + e["type"] == 0 else "FAIL (FP %d, FN %d, type %d)" % (e["fp"], e["fn"], e["type"])
    return "verifier %s; exact %s" % (a, b)


def report_group(title, rows, totals):
    print("### %s\n" % title)
    print("| Case | Size | Bound | Tiles | Exit codes | Verbatim blocks | Bound check | FTK verifier | Exact check | Critical points (verifier / exact) | V1.5 on the same input |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for row in rows:
        runs = row["runs"]
        tiles = "/".join(str(r["tile"]) for r in runs)
        crashed = any(r.get(k, 0) not in (0, 1, 2) for r in runs for k in ("rc_c", "rc_d", "rc_b", "rc_v"))
        finished = all(r.get("rc_c") == 0 and r.get("rc_d") == 0 for r in runs)
        exits = "ok" if finished and not crashed else "; ".join(
            "t%d: c=%s d=%s %s" % (r["tile"], r.get("rc_c"), r.get("rc_d", "-"), r.get("msg", "")) for r in runs)
        verb = "/".join(str(r.get("verbatim", "-")) for r in runs)
        counts = ""
        if finished:
            vs = {r["ver"][0] if r["ver"] else None for r in runs}
            counts = "%s / %d" % ("/".join(str(x) for x in sorted(vs, key=str)), runs[0]["exact"]["original"])
        extra = ""
        if any("nonfinite" in r for r in runs):
            extra = " (%d non-finite values, %d not restored bit for bit)" % (runs[0].get("nonfinite", 0), sum(r.get("nonfinite_changed", 0) for r in runs))
        print("| %s | %dx%d | %g | %s | %s | %s | %s%s | %s | %s | %s | %s |" % (
            row["name"], row["r1"], row["r2"], row["eb"], tiles, exits, verb, cell(runs, "bound"), extra,
            cell(runs, "ver"), cell(runs, "exact"), counts, v15_cell(row["v15"])))
        for r in runs:
            totals["runs"] += 1
            if crashed or not (r.get("rc_c") == 0 and r.get("rc_d") == 0):
                totals["not_finished"].append("%s eb %g tile %d" % (row["name"], row["eb"], r["tile"]))
                continue
            if r["rc_b"] != 0:
                totals["bound_fail"].append("%s eb %g tile %d" % (row["name"], row["eb"], r["tile"]))
            if r.get("nonfinite_changed"):
                totals["bound_fail"].append("%s eb %g tile %d (non-finite value changed)" % (row["name"], row["eb"], r["tile"]))
            e = r["exact"]
            ex_fail = e["fp"] + e["fn"] + e["type"] != 0
            if ex_fail:
                totals["exact_fail"].add((row["name"], row["eb"]))
            if r["rc_v"] != 0 and not ex_fail:
                totals["verifier_only"].add((row["name"], row["eb"]))
    print()


def error_cases():
    """Invalid arguments and damaged files: (description, command, expectation)."""
    d = os.path.join(ARGS.work, "errors")
    os.makedirs(d, exist_ok=True)
    out = []
    u, v = smooth(67, 101, 23)
    u[20:30, 40:60] = 0; v[20:30, 40:60] = 0
    write_field(os.path.join(d, "u.dat"), u)
    write_field(os.path.join(d, "v.dat"), v)
    for s in ((3, 3), (1, 1), (2, 8), (3, 500), (500, 3), (0, 0)):
        write_field(os.path.join(d, "u_%dx%d.dat" % s), np.ones(s))
        write_field(os.path.join(d, "v_%dx%d.dat" % s), np.ones(s))
        out.append(("size %dx%d (below the minimum of 4)" % s, [exe("cpszg_2d_v1_6"), "u_%dx%d.dat" % s, "v_%dx%d.dat" % s, str(s[0]), str(s[1]), "0.1"], "error"))
    for eb in ("0", "-0.1", "nan", "inf"):
        out.append(("bound %s" % eb, [exe("cpszg_2d_v1_6"), "u.dat", "v.dat", "67", "101", eb], "error"))
    out.append(("tile size 7", [exe("cpszg_2d_v1_6"), "u.dat", "v.dat", "67", "101", "0.1", "7"], "error"))
    out.append(("missing input file", [exe("cpszg_2d_v1_6"), "nothing.dat", "v.dat", "67", "101", "0.1"], "error"))
    out.append(("dimensions that do not match the file size", [exe("cpszg_2d_v1_6"), "u.dat", "v.dat", "68", "101", "0.1"], "error"))

    rc, text = run([exe("cpszg_2d_v1_6"), "u.dat", "v.dat", "67", "101", "0.1", "16"], cwd=d)
    if rc != 0:
        return d, out, None
    good = open(os.path.join(d, "u.dat.flcpsz"), "rb").read()
    r1, r2 = struct.unpack_from("<QQ", good, 8)
    zu, zv = struct.unpack_from("<II", good, 32)
    s0, s1, tb, lb = struct.unpack_from("<QQQQ", good, 40)
    n = r1 * r2
    mask = ((n + 31) // 32) * 4
    blocks = ((r1 + 7) // 8) * ((r2 + 7) // 8)
    o_stream = 96
    o_tiles = o_stream + s0 + s1
    o_land = o_tiles + 2 * tb
    o_zu = o_land + lb
    info = "valid file: %d bytes, zero-bound points %d / %d, land bitpack %d bytes" % (len(good), zu, zv, lb)

    def mutate(name, fn, expect):
        b = bytearray(good)
        b = fn(b)
        open(os.path.join(d, name + ".flcpsz"), "wb").write(b)
        out.append((name.replace("_", " "), [exe("decpszg_2d_v1_6"), name + ".flcpsz", "x_u.out", "x_v.out"], expect))

    def flip(offset, bit=0x10):
        def f(b):
            b[offset] ^= bit
            return b
        return f

    mutate("zero_length_file", lambda b: b[:0], "error")
    for cut in (10, 95, 96, 96 + 48, o_tiles - 1, o_land + 3, len(good) - 1):
        mutate("truncated_to_%d_bytes" % cut, lambda b, c=cut: b[:c], "error")
    mutate("four_trailing_bytes", lambda b: b + b"\0\0\0\0", "error")
    for name, off in (("magic", 0), ("rows", 8), ("columns", 16), ("tile_size", 28), ("zero_bound_count_U", 32),
                      ("stream_bytes_U", 40), ("tile_bytes", 56), ("land_bitpack_bytes", 64)):
        mutate("header_byte_flipped_in_" + name, flip(off), "error")
    mutate("stream_header_magic_flipped", flip(o_stream), "error")
    mutate("stream_header_columns_flipped", flip(o_stream + 8), "error")
    mutate("stream_header_total_bytes_flipped", flip(o_stream + 32), "error")
    mutate("rate_byte_flipped", flip(o_stream + 48 + blocks // 2, 0x01), "error")
    if zu:
        mutate("zero_bound_mask_bit_flipped", flip(o_zu + mask // 2), "error")
    # Segments without redundancy: a change cannot be detected without a checksum; the decoder must still not crash.
    mutate("payload_byte_flipped", flip(o_stream + 48 + ((blocks + 3) & ~3) + 200), "no crash")
    mutate("tile_level_byte_flipped", flip(o_tiles + tb // 2, 0x01), "no crash")
    if lb:
        mutate("land_bit_flipped", flip(o_land + lb // 2), "no crash")
    if zu:
        mutate("zero_bound_value_byte_flipped", flip(o_zu + mask + 2), "no crash")
    mutate("bound_field_in_header_flipped", flip(24), "no crash")
    return d, out, info


def report_errors(totals):
    d, cases, info = error_cases()
    print("### Invalid arguments and damaged files\n")
    if info:
        print("Damaged files are made from one valid 67 x 101 file (%s).\n" % info)
    print("| Case | Expected | Exit code | Error message (last line of stderr, or of stdout if stderr is empty) | Verdict |")
    print("|---|---|---|---|---|")
    for name, cmd, expect in cases:
        try:  # error messages go to stderr, so read it separately from the progress lines on stdout
            p = subprocess.run(cmd, cwd=d, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
            rc, err, text = p.returncode, p.stderr.decode(errors="replace"), p.stdout.decode(errors="replace")
        except subprocess.TimeoutExpired:
            rc, err, text = -999, "TIMEOUT", ""
        lines = [line for line in (err if err.strip() else text).strip().splitlines() if line.strip()]
        last = lines[-1][:110].replace("|", "/") if lines else ""
        crashed = rc not in (0, 1, 2)
        ok = (not crashed) and (rc != 0 if expect == "error" else True)
        verdict = "ok" if ok else ("CRASH" if crashed else "ACCEPTED")
        print("| %s | %s | %d | %s | %s |" % (name, "clear error" if expect == "error" else "no crash (undetectable without a checksum)", rc, last, verdict))
        totals["error_runs"] += 1
        if not ok:
            totals["error_bad"].append(name)
    print()
    if not ARGS.keep:
        shutil.rmtree(d, ignore_errors=True)


def main():
    global ARGS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bin")
    ap.add_argument("work")
    ap.add_argument("--ocean", nargs=2, metavar=("U", "V"))
    ap.add_argument("--tau", nargs=2, metavar=("U", "V"))
    ap.add_argument("--tau-cleared", nargs=2, metavar=("U", "V"))
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--keep", action="store_true", help="keep the fields and outputs of every case in WORK_DIR")
    ARGS = ap.parse_args()
    ARGS.bin = os.path.abspath(ARGS.bin)
    ARGS.work = os.path.abspath(ARGS.work)
    os.makedirs(ARGS.work, exist_ok=True)

    totals = {"runs": 0, "not_finished": [], "bound_fail": [], "exact_fail": set(), "verifier_only": set(),
              "error_runs": 0, "error_bad": []}
    print("# V1.6 robustness tests\n")
    print("Columns: a single verdict means all listed tile sizes agree, otherwise one verdict per tile size. `Exact check` is the sign-of-determinant check of check_critical_points.py over the whole domain; `FTK verifier` is factz_verify_cpszg_2d on its interior domain. `V1.5 on the same input` is filled in only when V1.6 does not pass a critical-point check.\n")
    synthetic = build_cases()
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, ARGS.jobs)) as pool:
        for title, cases in synthetic:
            rows = [row for rows in pool.map(do_case, cases) for row in rows]
            report_group(title, rows, totals)
    for title, cases in real_cases():  # large fields: one at a time
        rows = [row for case in cases for row in do_case(case)]
        report_group(title, rows, totals)
    report_errors(totals)

    print("## Summary\n")
    print("- V1.6 round trips: %d; did not finish or crashed: %d%s." % (
        totals["runs"], len(totals["not_finished"]), (" (" + "; ".join(totals["not_finished"]) + ")") if totals["not_finished"] else ""))
    print("- Round trips with a point over its bound or a non-finite value not restored: %d%s." % (
        len(totals["bound_fail"]), (" (" + "; ".join(totals["bound_fail"]) + ")") if totals["bound_fail"] else ""))
    names = sorted("%s at bound %g" % x for x in totals["exact_fail"])
    print("- Inputs on which the exact critical-point check reports a change: %d%s." % (len(names), (" (" + "; ".join(names) + ")") if names else ""))
    names = sorted("%s at bound %g" % x for x in totals["verifier_only"])
    print("- Inputs on which only the FTK verifier reports a change (the exact check passes): %d%s." % (len(names), (" (" + "; ".join(names) + ")") if names else ""))
    print("- Invalid-argument and damaged-file cases: %d; crashed or wrongly accepted: %d%s." % (
        totals["error_runs"], len(totals["error_bad"]), (" (" + "; ".join(totals["error_bad"]) + ")") if totals["error_bad"] else ""))
    bad = totals["not_finished"] or totals["bound_fail"] or totals["error_bad"]
    sys.exit(2 if bad else 0)


if __name__ == "__main__":
    main()
