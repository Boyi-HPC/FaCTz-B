#!/usr/bin/env python3
"""Summarize the logs written by benchmark_v15_v16.sh as Markdown tables (standard library only).

    summarize_benchmark.py OUT_DIR NAME R1 R2 [NAME R1 R2 ...]

Set RUNS_CSV=path to also write one line per run (all parsed times) as CSV.
"""
import glob
import os
import random
import re
import statistics
import sys

VARIANTS = [("v15_hf", "V1.5 Huffman"), ("v15_ans", "V1.5 ANS"),
            ("v15r4096_hf", "V1.5 Huffman, radius 4096"), ("v15r4096_ans", "V1.5 ANS, radius 4096"),
            ("v16_t16", "V1.6 fixed-length, 16x16 tiles"), ("v16_t8", "V1.6 fixed-length, 8x8 tiles")]
BASELINES = ("v15_hf", "v15_ans", "v15r4096_hf", "v15r4096_ans")
STAGES = [("derive_eb", "derive_eb"), ("special_cls", "special_cls"), ("word_scan", "word_scan"),
          ("zero_pack", "zero_pack"), ("lorenzo", "lorenzo"), ("huffman", "huffman"), ("ans", "ans"),
          ("fl_encode", "fl_encode")]
BOOTSTRAP_RESAMPLES = 10000
BOOTSTRAP_SEED = 20261205


def real_run(text):
    """The part of a log that belongs to the real field: everything after the warm-up, or nothing if the
    program stopped during its warm-up (its stage lines would otherwise be mistaken for real ones)."""
    if "GPU warmup" not in text:
        return text
    pos = text.rfind("=== warmup done")
    return text[pos:] if pos >= 0 else ""


def block(text, title):
    pos = text.rfind("\n" + title)
    return text[pos:] if pos >= 0 else ""


def number(pattern, text):
    m = re.search(pattern, text)
    return float(m.group(1)) if m else None


def parse_compress(path):
    text = real_run(open(path, errors="replace").read())
    out = {}
    e2e = block(text, "GPU_RESIDENT_E2E")
    out["event"] = number(r"CUDA event :\s*([0-9.]+) ms", e2e)
    out["wall"] = number(r"wall\s*:\s*([0-9.]+) ms", e2e)
    if out["event"] is not None:  # stage times count only for a run that finished
        stages = block(text, "COMPRESS_TIME")
        for key, _ in STAGES:
            v = number(r"\n\s*%s\s*:\s*([0-9.]+) ms" % key, stages)
            if v is not None:
                out[key] = v
    return out


def parse_decompress(path):
    text = real_run(open(path, errors="replace").read())
    e2e = block(text, "GPU_RESIDENT_DECOMPRESSION_E2E")
    return {"event": number(r"CUDA event :\s*([0-9.]+) ms", e2e), "wall": number(r"wall\s*:\s*([0-9.]+) ms", e2e)}


def run_numbers(out_dir, name, key):
    """Repetition numbers of one variant: 1..RUNS of the last timed session if runs.txt exists."""
    d = os.path.join(out_dir, name, key)
    runs_file = os.path.join(out_dir, name, "runs.txt")
    if os.path.exists(runs_file):
        return [i for i in range(1, int(open(runs_file).read()) + 1) if os.path.exists(os.path.join(d, "c_%d.log" % i))]
    return sorted(int(re.search(r"c_(\d+)\.log$", p).group(1)) for p in glob.glob(os.path.join(d, "c_*.log")))


def stats(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    return {"n": len(values), "median": statistics.median(values), "mean": statistics.fmean(values),
            "sd": statistics.stdev(values) if len(values) > 1 else 0.0, "min": min(values), "max": max(values),
            "values": values}


def fmt(s, digits=3):
    return "n/a" if s is None else "%.*f" % (digits, s["median"])


def spread(s, digits=3):
    return "n/a" if s is None else "%.*f - %.*f, mean %.*f, SD %.*f" % (digits, s["min"], digits, s["max"], digits, s["mean"], digits, s["sd"])


def ratio_interval(base, new, rng):
    """95% bootstrap interval of median(base) / median(new); the runs of each variant are resampled independently."""
    ratios = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        b = statistics.median(rng.choices(base, k=len(base)))
        n = statistics.median(rng.choices(new, k=len(new)))
        ratios.append(b / n)
    ratios.sort()
    return ratios[int(0.025 * len(ratios))], ratios[int(0.975 * len(ratios)) - 1]


def speedup_cell(base, new, rng):
    lo, hi = ratio_interval(base["values"], new["values"], rng)
    return "%.2fx [%.2f, %.2f]; fastest %.2fx" % (base["median"] / new["median"], lo, hi, base["min"] / new["min"])


def dataset(out_dir, name, r1, r2):
    raw_bytes = 2 * r1 * r2 * 4
    gb = raw_bytes / 1e9
    rng = random.Random(BOOTSTRAP_SEED)
    rows = []
    for key, label in VARIANTS:
        d = os.path.join(out_dir, name, key)
        runs = run_numbers(out_dir, name, key)
        if not runs:
            continue
        comp = {i: parse_compress(os.path.join(d, "c_%d.log" % i)) for i in runs}
        deco = {i: (parse_decompress(os.path.join(d, "d_%d.log" % i)) if os.path.exists(os.path.join(d, "d_%d.log" % i)) else {}) for i in runs}
        size = int(open(os.path.join(d, "size.txt")).read())
        verify = open(os.path.join(d, "verify.log"), errors="replace").read()
        cp = re.search(r"orig=(\d+)\s+decomp=(\d+)\s+matched=(\d+)\s+FP=(\d+)\s+FN=(\d+)\s+type_mismatch=(\d+)", verify)
        check_path = os.path.join(d, "check.log")
        check = open(check_path, errors="replace").read() if os.path.exists(check_path) else ""
        order = {}
        order_path = os.path.join(d, "order.txt")
        if os.path.exists(order_path):
            for line in open(order_path):
                i, pos = line.split()
                order[int(i)] = int(pos)
        rows.append({
            "key": key, "label": label, "size": size, "cr": raw_bytes / size, "runs": len(runs),
            "comp": comp, "deco": deco, "order": order,
            "c_event": stats([comp[i]["event"] for i in runs]), "c_wall": stats([comp[i]["wall"] for i in runs]),
            "d_event": stats([deco[i].get("event") for i in runs]), "d_wall": stats([deco[i].get("wall") for i in runs]),
            "stages": {k: stats([comp[i].get(k) for i in runs]) for k, _ in STAGES},
            "cp": cp.groups() if cp else None, "verify_pass": "result: PASS" in verify,
            "over": sum(int(x) for x in re.findall(r"over bound=(\d+)", check)) if check else None,
            "check_pass": ("result: PASS" in check) if check else None,
        })
    if not rows:
        return
    base = rows[0]
    print("## %s (%d x %d, %.2f MB of float32 for U and V together)\n" % (name, r1, r2, raw_bytes / 1e6))
    if all(r["order"] for r in rows):
        order_note = "the starting variant rotates from one repetition to the next (order.txt)"
    else:
        order_note = "no order.txt, so the order of the variants inside a repetition is not recorded (sessions run by the script before it rotated the order used one fixed order)"
    print("%d repetitions per variant; %s. Each program prints its GPU-resident end-to-end time twice: as the time between two CUDA events on the device, and as the host clock around the same code including the wait for the stop event. Tables give the median over the repetitions and the fastest repetition in parentheses; throughput = uncompressed bytes / median time, in GB/s (10^9 bytes).\n" % (base["runs"], order_note))
    for r in rows:
        for what, s in (("compression", r["c_event"]), ("decompression", r["d_event"])):
            missing = r["runs"] - (s["n"] if s else 0)
            if missing:
                print("%s: %d of %d %s runs ended with an error before the timed section and have no time; the statistics use the other %d.\n" % (
                    r["label"], missing, r["runs"], what, r["runs"] - missing))
    for title, c, dd in (("CUDA-event time", "c_event", "d_event"), ("Host-clock time", "c_wall", "d_wall")):
        print("%s:\n" % title)
        print("| Variant | File bytes | Ratio | Compress ms, median (min) | GB/s | Decompress ms, median (min) | GB/s |")
        print("|---|---|---|---|---|---|---|")
        for r in rows:
            cell = lambda s: "n/a | n/a" if s is None else "%s (%.3f) | %.1f" % (fmt(s), s["min"], gb / (s["median"] / 1e3))
            print("| %s | %d | %.3f | %s | %s |" % (r["label"], r["size"], r["cr"], cell(r[c]), cell(r[dd])))
        print()
    print("Correctness of the file produced by the last repetition, decoded once more after the timed runs (critical points by factz_verify_cpszg_2d; points over their bound by factz_check_flcpsz_2d, which exists only for .flcpsz):\n")
    print("| Variant | Critical points original / decompressed / matched | False positive / false negative / type mismatch | Points over bound |")
    print("|---|---|---|---|")
    for r in rows:
        cp = r["cp"]
        print("| %s | %s | %s | %s |" % (
            r["label"], "%s / %s / %s" % cp[:3] if cp else "n/a",
            ("%s / %s / %s" % cp[3:]) + (" (PASS)" if r["verify_pass"] else " (FAIL)") if cp else "n/a",
            "not checked" if r["over"] is None else "%d (%s)" % (r["over"], "PASS" if r["check_pass"] else "FAIL")))
    print()
    ref = {r["key"]: r for r in rows}
    print("V1.6 against V1.5. Speed-up = V1.5 time / V1.6 time, from the medians, with a 95%% bootstrap interval of that ratio in brackets (%d resamples, the runs of each variant resampled independently), and from the fastest repetitions. The last column counts the repetitions in which V1.6 was the slower of the two (compression / decompression, CUDA event).\n" % BOOTSTRAP_RESAMPLES)
    print("| V1.6 variant | Baseline | Ratio change | Compress, CUDA event | Decompress, CUDA event | Compress, host clock | Decompress, host clock | V1.6 slower in the same repetition |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        if not r["key"].startswith("v16"):
            continue
        for b in BASELINES:
            if b not in ref:
                continue
            br = ref[b]
            cells = ["%+.1f%%" % ((r["cr"] / br["cr"] - 1) * 100)]
            for which in ("c_event", "d_event", "c_wall", "d_wall"):
                cells.append("n/a" if br[which] is None or r[which] is None else speedup_cell(br[which], r[which], rng))
            slower = []
            for table in ("comp", "deco"):
                pairs = [(br[table][i].get("event"), r[table][i].get("event")) for i in r[table] if i in br[table]]
                pairs = [(x, y) for x, y in pairs if x is not None and y is not None]
                slower.append("%d of %d" % (sum(1 for x, y in pairs if y > x), len(pairs)))
            print("| %s | %s | %s | %s |" % (r["label"], br["label"], " | ".join(cells), " / ".join(slower)))
    print()
    print("Spread of the end-to-end times (min - max, mean, SD over the repetitions, ms):\n")
    print("| Variant | Compress CUDA event | Compress host clock | Decompress CUDA event | Decompress host clock |")
    print("|---|---|---|---|---|")
    for r in rows:
        print("| %s | %s | %s | %s | %s |" % (r["label"], spread(r["c_event"]), spread(r["c_wall"]), spread(r["d_event"]), spread(r["d_wall"])))
    print()
    print("Compression stages (median of each stage's CUDA-event time, ms; a stage a variant does not have is blank). Medians of separate stages do not add up to the median of the whole. `huffman` is the figure V1.5 prints: the longer of the two histogram kernels plus the two encode kernels; the two encodes run at the same time on two host threads, and the CPU codebook construction is not included, so this column is neither additive nor the elapsed time of the Huffman step.\n")
    print("| Variant | " + " | ".join(label for _, label in STAGES) + " | End to end |")
    print("|---|" + "---|" * (len(STAGES) + 1))
    for r in rows:
        print("| %s | %s | %s |" % (r["label"], " | ".join("" if r["stages"][k] is None else fmt(r["stages"][k]) for k, _ in STAGES), fmt(r["c_event"])))
    print()
    positions = sorted({p for r in rows for p in r["order"].values()})
    if positions:
        print("Position check: median `derive_eb` time (the first timed kernel, identical code in every variant) by the position of the run inside its repetition, over all variants (ms):\n")
        print("| Position | " + " | ".join(str(p) for p in positions) + " |")
        print("|---|" + "---|" * len(positions))
        cells = []
        for p in positions:
            vals = [r["comp"][i].get("derive_eb") for r in rows for i in r["comp"] if r["order"].get(i) == p]
            vals = [v for v in vals if v is not None]
            cells.append("%.3f (n=%d)" % (statistics.median(vals), len(vals)) if vals else "n/a")
        print("| derive_eb median | " + " | ".join(cells) + " |")
        print()


def write_csv(out_dir, names, path):
    cols = ["event", "wall"] + [k for k, _ in STAGES]
    with open(path, "w") as f:
        f.write("dataset,variant,run,position,compress_event_ms,compress_wall_ms,%s,decompress_event_ms,decompress_wall_ms\n" % ",".join(k + "_ms" for k, _ in STAGES))
        for name in names:
            for key, _ in VARIANTS:
                d = os.path.join(out_dir, name, key)
                order = {}
                if os.path.exists(os.path.join(d, "order.txt")):
                    for line in open(os.path.join(d, "order.txt")):
                        i, pos = line.split()
                        order[int(i)] = pos
                for i in run_numbers(out_dir, name, key):
                    c = parse_compress(os.path.join(d, "c_%d.log" % i))
                    dpath = os.path.join(d, "d_%d.log" % i)
                    dd = parse_decompress(dpath) if os.path.exists(dpath) else {}
                    cells = ["" if c.get(k) is None else "%.3f" % c[k] for k in cols]
                    cells += ["" if dd.get(k) is None else "%.3f" % dd[k] for k in ("event", "wall")]
                    f.write("%s,%s,%d,%s,%s\n" % (name, key, i, order.get(i, ""), ",".join(cells)))


def main():
    args = sys.argv[1:]
    if len(args) < 4 or (len(args) - 1) % 3 != 0:
        sys.exit(__doc__)
    out_dir = args[0]
    for i in range(1, len(args), 3):
        dataset(out_dir, args[i], int(args[i + 1]), int(args[i + 2]))
    if os.environ.get("RUNS_CSV"):
        write_csv(out_dir, [args[i] for i in range(1, len(args), 3)], os.environ["RUNS_CSV"])


if __name__ == "__main__":
    main()
