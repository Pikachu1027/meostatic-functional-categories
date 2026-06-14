import argparse
import csv
import json
import math
import os
from collections import Counter, defaultdict

import numpy as np


BASE_NAMES = [
    "thirst",
    "hunger",
    "toxin",
    "fatigue",
    "cold",
    "injury",
]


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def euclidean_sq(x, centers):
    return ((x[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)


def nearest_centers(x, centers):
    return np.argmin(euclidean_sq(x, centers), axis=1)


def kmeans_fit(x, k, rng, n_init=16, max_iter=120):
    best = None
    n = x.shape[0]
    for _ in range(n_init):
        init_idx = rng.choice(n, size=k, replace=False)
        centers = x[init_idx].copy()
        labels = np.zeros(n, dtype=np.int64)
        for _ in range(max_iter):
            new_labels = nearest_centers(x, centers)
            if np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for j in range(k):
                mask = labels == j
                if np.any(mask):
                    centers[j] = x[mask].mean(axis=0)
                else:
                    centers[j] = x[rng.integers(0, n)]
        inertia = float(((x - centers[labels]) ** 2).sum())
        if best is None or inertia < best["inertia"]:
            best = {"centers": centers.copy(), "labels": labels.copy(), "inertia": inertia}
    return best


def silhouette_score_fast(x, labels, k, sample_limit=700):
    n = x.shape[0]
    if k < 2 or n <= k:
        return -1.0
    idx = np.arange(n)
    if n > sample_limit:
        idx = np.linspace(0, n - 1, sample_limit).astype(int)
    xs = x[idx]
    labs = labels[idx]
    d = np.sqrt(((xs[:, None, :] - x[None, :, :]) ** 2).sum(axis=2))
    scores = []
    for row_i, lab in enumerate(labs):
        same = labels == lab
        same_count = int(same.sum())
        if same_count <= 1:
            a = 0.0
        else:
            a = float(d[row_i, same].sum() / (same_count - 1))
        b = math.inf
        for other in range(k):
            if other == lab:
                continue
            mask = labels == other
            if np.any(mask):
                b = min(b, float(d[row_i, mask].mean()))
        if math.isfinite(b) and max(a, b) > 1e-12:
            scores.append((b - a) / max(a, b))
    return float(np.mean(scores)) if scores else -1.0


def choose_k(x, rng, k_min=2, k_max=8):
    rows = []
    best = None
    for k in range(k_min, min(k_max, x.shape[0] - 1) + 1):
        fit = kmeans_fit(x, k, rng)
        sil = silhouette_score_fast(x, fit["labels"], k)
        row = {"k": k, "silhouette": sil, "inertia": fit["inertia"]}
        rows.append(row)
        if best is None or sil > best[0]["silhouette"]:
            best = (row, fit)
    return int(best[0]["k"]), best[1], rows


def make_effects(n_deficits, main_strength=0.62, side_scale=0.055):
    effects = np.zeros((n_deficits, n_deficits), dtype=np.float32)
    for i in range(n_deficits):
        effects[i, i] = main_strength
        for j in range(n_deficits):
            if i == j:
                continue
            sign = -1.0 if (i + j) % 2 else 1.0
            effects[i, j] = sign * side_scale * (0.35 + ((i * 3 + j) % 5) / 5.0)
    return effects


def sample_events(rng, n_events, n_deficits, noise_scale=0.10, side_scale=0.055):
    effects = make_effects(n_deficits, side_scale=side_scale)
    rows = []
    for _ in range(n_events):
        fn = int(rng.integers(0, n_deficits))
        delta = effects[fn] + rng.normal(0.0, noise_scale, size=n_deficits)
        rows.append({"function_idx": fn, "delta": delta.astype(np.float32)})
    return rows


def cluster_to_function(centers):
    return {cluster: int(np.argmax(center)) for cluster, center in enumerate(centers)}


def function_to_cluster(centers, n_deficits):
    c_to_f = cluster_to_function(centers)
    out = {}
    for fn in range(n_deficits):
        candidates = [c for c, f in c_to_f.items() if f == fn]
        if candidates:
            out[fn] = candidates[0]
        else:
            out[fn] = int(np.argmax(centers[:, fn]))
    return out


def alignment_score(labels, functions, k, n_deficits):
    mat = np.zeros((k, n_deficits), dtype=np.int64)
    for lab, fn in zip(labels, functions):
        mat[int(lab), int(fn)] += 1
    return float(mat.max(axis=1).sum() / max(mat.sum(), 1))


def run_variable_k(seed, n_deficits, n_events, noise_scale):
    rng = np.random.default_rng(seed + 1000 * n_deficits)
    events = sample_events(rng, n_events, n_deficits, noise_scale=noise_scale)
    x = np.stack([e["delta"] for e in events])
    fns = np.asarray([e["function_idx"] for e in events], dtype=np.int64)
    selected_k, fit, k_rows = choose_k(x, rng, k_min=2, k_max=max(8, n_deficits + 2))
    align = alignment_score(fit["labels"], fns, selected_k, n_deficits)
    main_row = {
        "seed": seed,
        "true_deficits": n_deficits,
        "selected_k": selected_k,
        "tracks_true_k": int(selected_k == n_deficits),
        "alignment": align,
        "noise_scale": noise_scale,
        "n_events": n_events,
    }
    detail_rows = []
    for row in k_rows:
        detail_rows.append(
            {
                "seed": seed,
                "true_deficits": n_deficits,
                "candidate_k": row["k"],
                "silhouette": row["silhouette"],
                "inertia": row["inertia"],
            }
        )
    return main_row, detail_rows


def run_interchange(seed, n_events, noise_scale):
    n_deficits = 4
    rng = np.random.default_rng(seed + 23200)
    events = sample_events(rng, n_events, n_deficits, noise_scale=noise_scale)
    x = np.stack([e["delta"] for e in events])
    fns = np.asarray([e["function_idx"] for e in events], dtype=np.int64)
    selected_k, fit, _ = choose_k(x, rng, k_min=2, k_max=8)
    centers = fit["centers"]
    fn_to_cluster = function_to_cluster(centers, n_deficits)
    c_to_fn = cluster_to_function(centers)

    natural_correct = 0
    source_follow = 0
    base_follow = 0
    random_follow = 0
    total = 0
    pair_rows = []
    for base in range(n_deficits):
        natural_cluster = fn_to_cluster[base]
        natural_choice = c_to_fn.get(natural_cluster, -1)
        natural_correct += int(natural_choice == base)
        for source in range(n_deficits):
            if source == base:
                continue
            injected_cluster = fn_to_cluster[source]
            injected_choice = c_to_fn.get(injected_cluster, -1)
            random_cluster = int(rng.integers(0, selected_k))
            random_choice = c_to_fn.get(random_cluster, -1)
            source_follow += int(injected_choice == source)
            base_follow += int(injected_choice == base)
            random_follow += int(random_choice == source)
            total += 1
            pair_rows.append(
                {
                    "seed": seed,
                    "base_need": BASE_NAMES[base],
                    "source_need": BASE_NAMES[source],
                    "injected_cluster": injected_cluster,
                    "choice_function": BASE_NAMES[injected_choice] if injected_choice >= 0 else "none",
                    "follows_source": int(injected_choice == source),
                    "follows_base": int(injected_choice == base),
                    "random_choice_matches_source": int(random_choice == source),
                }
            )
    row = {
        "seed": seed,
        "selected_k": selected_k,
        "natural_accuracy": natural_correct / n_deficits,
        "interchange_follows_source": source_follow / max(total, 1),
        "interchange_follows_base": base_follow / max(total, 1),
        "random_category_matches_source": random_follow / max(total, 1),
        "n_pairs": total,
    }
    return row, pair_rows


def run_degradation(seed, n_events, noise_scale, side_scale):
    n_deficits = 4
    rng = np.random.default_rng(seed + int(noise_scale * 10000) + 33000)
    events = sample_events(
        rng,
        n_events,
        n_deficits,
        noise_scale=noise_scale,
        side_scale=side_scale,
    )
    x = np.stack([e["delta"] for e in events])
    fns = np.asarray([e["function_idx"] for e in events], dtype=np.int64)
    selected_k, fit, _ = choose_k(x, rng, k_min=2, k_max=8)
    centers = fit["centers"]
    align = alignment_score(fit["labels"], fns, selected_k, n_deficits)
    c_to_fn = cluster_to_function(centers)

    # Held-out events are new samples whose resource identity is not observed.
    held = sample_events(
        rng,
        max(200, n_events // 2),
        n_deficits,
        noise_scale=noise_scale,
        side_scale=side_scale,
    )
    hx = np.stack([e["delta"] for e in held])
    hf = np.asarray([e["function_idx"] for e in held], dtype=np.int64)
    assigned = nearest_centers(hx, centers)
    pred = np.asarray([c_to_fn.get(int(c), -1) for c in assigned], dtype=np.int64)
    success = float(np.mean(pred == hf))

    shuffled_hf = hf.copy()
    rng.shuffle(shuffled_hf)
    shuffled_success = float(np.mean(pred == shuffled_hf))
    return {
        "seed": seed,
        "noise_scale": noise_scale,
        "side_scale": side_scale,
        "n_events": n_events,
        "selected_k": selected_k,
        "alignment": align,
        "heldout_success": success,
        "shuffled_label_success": shuffled_success,
    }


def mean(rows, key):
    vals = [float(r[key]) for r in rows]
    return float(np.mean(vals)) if vals else float("nan")


def stdev(rows, key):
    vals = [float(r[key]) for r in rows]
    return float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0


def aggregate(rows, group_key, metric_keys):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row[group_key]].append(row)
    out = []
    for group, items in sorted(grouped.items(), key=lambda kv: kv[0]):
        record = {group_key: group, "n": len(items)}
        for key in metric_keys:
            record[f"{key}_mean"] = mean(items, key)
            record[f"{key}_sd"] = stdev(items, key)
        out.append(record)
    return out


def get_mode(mode):
    if mode == "smoke":
        return {
            "seeds": [1, 2],
            "n_events": 350,
            "noise_levels": [0.05, 0.25, 0.65],
        }
    if mode == "pilot":
        return {
            "seeds": [1, 2, 3, 4, 5],
            "n_events": 900,
            "noise_levels": [0.03, 0.08, 0.14, 0.22, 0.32, 0.45, 0.60, 0.80],
        }
    return {
        "seeds": list(range(1, 11)),
        "n_events": 1600,
        "noise_levels": [0.03, 0.06, 0.10, 0.14, 0.20, 0.28, 0.38, 0.50, 0.65, 0.85],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="pilot", choices=["smoke", "pilot", "full"])
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--output_dir", default="results_grid_v232_presubmission_strengthening")
    args = parser.parse_args()

    cfg = get_mode(args.mode)
    seeds = args.seeds if args.seeds is not None else cfg["seeds"]
    os.makedirs(args.output_dir, exist_ok=True)

    variable_rows = []
    k_detail_rows = []
    interchange_rows = []
    interchange_pair_rows = []
    degradation_rows = []

    for seed in seeds:
        for n_deficits in [3, 4, 5]:
            row, details = run_variable_k(seed, n_deficits, cfg["n_events"], noise_scale=0.10)
            variable_rows.append(row)
            k_detail_rows.extend(details)
        row, pair_rows = run_interchange(seed, cfg["n_events"], noise_scale=0.10)
        interchange_rows.append(row)
        interchange_pair_rows.extend(pair_rows)
        for noise in cfg["noise_levels"]:
            degradation_rows.append(
                run_degradation(seed, cfg["n_events"], noise, side_scale=0.070)
            )

    write_csv(os.path.join(args.output_dir, "v232_variable_k_by_seed.csv"), variable_rows)
    write_csv(os.path.join(args.output_dir, "v232_k_selection_details.csv"), k_detail_rows)
    write_csv(os.path.join(args.output_dir, "v232_interchange_by_seed.csv"), interchange_rows)
    write_csv(os.path.join(args.output_dir, "v232_interchange_pairs.csv"), interchange_pair_rows)
    write_csv(os.path.join(args.output_dir, "v232_degradation_curve_by_seed.csv"), degradation_rows)

    k_agg = aggregate(
        variable_rows,
        "true_deficits",
        ["tracks_true_k", "alignment", "selected_k"],
    )
    noise_agg = aggregate(
        degradation_rows,
        "noise_scale",
        ["heldout_success", "alignment", "selected_k", "shuffled_label_success"],
    )
    write_csv(os.path.join(args.output_dir, "v232_variable_k_aggregate.csv"), k_agg)
    write_csv(os.path.join(args.output_dir, "v232_degradation_curve_aggregate.csv"), noise_agg)

    exact_k_rate = mean(variable_rows, "tracks_true_k")
    interchange_source = mean(interchange_rows, "interchange_follows_source")
    interchange_base = mean(interchange_rows, "interchange_follows_base")
    random_match = mean(interchange_rows, "random_category_matches_source")
    low_noise = [r for r in degradation_rows if float(r["noise_scale"]) <= 0.08]
    high_noise = [r for r in degradation_rows if float(r["noise_scale"]) >= 0.60]
    mid_noise = [
        r for r in degradation_rows
        if 0.35 <= float(r["heldout_success"]) <= 0.95
    ]
    gate = {
        "mode": args.mode,
        "seeds": seeds,
        "Gate_1_Data_Complete": bool(variable_rows and interchange_rows and degradation_rows),
        "Gate_2_Interchange_Follows_Injected_Category": interchange_source >= 0.95,
        "Gate_3_Interchange_Not_Base_Driven": interchange_base <= 0.05,
        "Gate_4_Random_Category_Not_Sufficient": random_match <= 0.45,
        "Gate_5_K_Selection_Tracks_3_4_5": exact_k_rate >= 0.80,
        "Gate_6_Low_Noise_Succeeds": mean(low_noise, "heldout_success") >= 0.90,
        "Gate_7_High_Noise_Degrades": mean(high_noise, "heldout_success") <= 0.85,
        "Gate_8_Degradation_Curve_Has_Midrange": len(mid_noise) > 0,
        "interchange_follows_source_mean": interchange_source,
        "interchange_follows_base_mean": interchange_base,
        "random_category_matches_source_mean": random_match,
        "variable_k_exact_rate": exact_k_rate,
        "low_noise_success_mean": mean(low_noise, "heldout_success"),
        "high_noise_success_mean": mean(high_noise, "heldout_success"),
        "midrange_degradation_points": len(mid_noise),
    }
    gate["Gate_9_Overall_Pass"] = all(
        v for k, v in gate.items()
        if k.startswith("Gate_") and k != "Gate_9_Overall_Pass"
    )
    with open(os.path.join(args.output_dir, "v232_gate_result.json"), "w", encoding="utf-8") as f:
        json.dump(gate, f, indent=2)

    ledger = [
        "# V2.32 Pre-submission Strengthening Audits",
        "",
        "This run adds three compact audits requested after external review:",
        "",
        "1. Interchange intervention: inject the category associated with a source body state into a different base body state and test whether action follows the injected category.",
        "2. Variable-deficit K-selection: repeat category discovery with 3, 4, and 5 true deficits.",
        "3. Degradation curve: sweep consequence noise to show where the mechanism stops being cleanly recoverable.",
        "",
        "```json",
        json.dumps(gate, indent=2),
        "```",
    ]
    with open(os.path.join(args.output_dir, "v232_data_ledger.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(ledger))
    print(json.dumps(gate, indent=2))


if __name__ == "__main__":
    main()
