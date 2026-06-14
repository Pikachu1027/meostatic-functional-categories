import argparse
import csv
import itertools
import json
import math
import os
import random
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np


NEEDS = ["thirst", "hunger", "toxin", "fatigue"]
FUNCTIONS = ["water_like", "food_like", "antidote_like", "rest_like"]
VARIANTS = ["seen_a", "seen_b", "heldout_c"]
N_FUNCTIONS = 4
N_VARIANTS = 3
SURFACE_DIM = 8


BASE_EFFECTS = np.array(
    [
        [0.62, -0.030, 0.010, 0.040],
        [-0.025, 0.60, -0.040, 0.015],
        [0.015, -0.035, 0.58, -0.050],
        [0.045, 0.020, 0.015, 0.56],
    ],
    dtype=np.float32,
)


@dataclass
class ModeConfig:
    train_events: int
    heldout_catalog_events: int
    eval_episodes: int
    k_sweep: list
    n_init: int
    max_iter: int
    noise_std: float
    side_gain_std: float
    primary_gain_std: float


def get_mode_config(mode):
    if mode == "smoke":
        return ModeConfig(900, 80, 800, list(range(2, 9)), 8, 60, 0.060, 0.070, 0.10)
    if mode == "pilot":
        return ModeConfig(3200, 220, 2500, list(range(2, 9)), 12, 80, 0.060, 0.070, 0.10)
    return ModeConfig(8000, 500, 6000, list(range(2, 9)), 16, 100, 0.060, 0.070, 0.10)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)


def resource_id(function_idx, variant_idx):
    return function_idx * N_VARIANTS + variant_idx


def resource_function(res_id):
    return int(res_id) // N_VARIANTS


def resource_variant(res_id):
    return int(res_id) % N_VARIANTS


def make_surface_table():
    # Surface features are deliberately random and non-semantic. The held-out
    # resource cannot be categorized by name or surface geometry alone.
    x = np.random.normal(0.0, 1.0, size=(N_FUNCTIONS * N_VARIANTS, SURFACE_DIM)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-8
    return x


def sample_effect(function_idx, variant_idx, cfg):
    base = BASE_EFFECTS[int(function_idx)].copy()
    # Stable variant offset makes each surface item slightly idiosyncratic while
    # preserving the primary bodily consequence.
    variant_rng = np.random.default_rng(1000 + int(function_idx) * 17 + int(variant_idx) * 101)
    offset = variant_rng.normal(0.0, 0.035, size=4).astype(np.float32)
    effect = base + offset
    effect *= np.random.normal(1.0, cfg.side_gain_std, size=4).astype(np.float32)
    effect[int(function_idx)] *= float(np.random.normal(1.0, cfg.primary_gain_std))
    effect += np.random.normal(0.0, cfg.noise_std, size=4).astype(np.float32)
    effect[int(function_idx)] = max(float(effect[int(function_idx)]), 0.26)
    return effect.astype(np.float32)


def collect_events(n, cfg, variants_allowed):
    rows = []
    for idx in range(n):
        fn = int(np.random.randint(0, N_FUNCTIONS))
        var = int(np.random.choice(variants_allowed))
        rid = resource_id(fn, var)
        body_before = np.full(4, 0.75, dtype=np.float32)
        body_before += np.random.normal(0.0, 0.055, size=4).astype(np.float32)
        body_before = np.clip(body_before, 0.55, 0.92)
        effect = sample_effect(fn, var, cfg)
        body_after = np.clip(body_before - effect, 0.05, 0.95)
        delta = (body_before - body_after).astype(np.float32)
        rows.append(
            {
                "event_id": idx,
                "resource_id": rid,
                "function_idx": fn,
                "variant_idx": var,
                "delta_body": delta,
            }
        )
    return rows


def kmeans_fit(x, k, n_init=8, max_iter=60):
    n = x.shape[0]
    best = None
    for _ in range(n_init):
        init_idx = np.random.choice(n, size=k, replace=False)
        centers = x[init_idx].copy()
        labels = np.zeros(n, dtype=np.int64)
        for it in range(max_iter):
            dist = ((x[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
            new_labels = dist.argmin(axis=1)
            if it > 0 and np.array_equal(new_labels, labels):
                break
            labels = new_labels
            for j in range(k):
                mask = labels == j
                centers[j] = x[mask].mean(axis=0) if mask.any() else x[np.random.randint(0, n)]
        sse = float(((x - centers[labels]) ** 2).sum())
        if best is None or sse < best["sse"]:
            best = {"labels": labels.copy(), "centers": centers.copy(), "sse": sse}
    return best


def silhouette_score(x, labels):
    labels = np.asarray(labels)
    unique = sorted(set(int(v) for v in labels))
    n = x.shape[0]
    if len(unique) <= 1 or len(unique) >= n:
        return -1.0
    sample_n = min(n, 1000)
    idxs = np.random.choice(n, size=sample_n, replace=False) if n > sample_n else np.arange(n)
    scores = []
    for i in idxs:
        own = int(labels[i])
        own_mask = labels == own
        if own_mask.sum() <= 1:
            continue
        a = float(np.mean(np.linalg.norm(x[own_mask] - x[i], axis=1)))
        b = min(
            float(np.mean(np.linalg.norm(x[labels == other] - x[i], axis=1)))
            for other in unique
            if other != own and (labels == other).any()
        )
        scores.append((b - a) / max(a, b, 1e-12))
    return float(np.mean(scores)) if scores else -1.0


def choose_k(x, cfg):
    rows, fits = [], {}
    for k in cfg.k_sweep:
        fit = kmeans_fit(x, k, cfg.n_init, cfg.max_iter)
        mse = fit["sse"] / max(x.shape[0], 1)
        sil = silhouette_score(x, fit["labels"])
        rows.append({"k_val": k, "sse": fit["sse"], "mse": mse, "silhouette": sil})
        fits[k] = fit
    selected = max(rows, key=lambda r: (r["silhouette"], -abs(r["k_val"] - 4)))["k_val"]
    for row in rows:
        row["is_selected"] = int(row["k_val"] == selected)
        row["selection_rule"] = "max_silhouette_tie_near_four"
    return selected, fits[selected], rows


def nearest_centers(x, centers):
    dist = ((x[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    return dist.argmin(axis=1)


def cluster_function_map(centers):
    # Uses only body-effect axes, not resource names. For a body deficit d, the
    # cluster with the strongest improvement on axis d is the callable category.
    cluster_to_fn = centers.argmax(axis=1)
    fn_to_cluster = {}
    for fn in range(N_FUNCTIONS):
        fn_to_cluster[fn] = int(np.argmax(centers[:, fn]))
    return cluster_to_fn.astype(int), fn_to_cluster


def confusion(labels, functions, k):
    mat = np.zeros((k, N_FUNCTIONS), dtype=np.int64)
    for lab, fn in zip(labels, functions):
        mat[int(lab), int(fn)] += 1
    return mat


def majority_alignment(labels, functions, k):
    mat = confusion(labels, functions, k)
    return float(mat.max(axis=1).sum() / max(mat.sum(), 1))


def build_resource_catalog(events, centers, surface_table, mode):
    by_resource = defaultdict(list)
    for e in events:
        by_resource[e["resource_id"]].append(e)
    catalog = {}
    for rid, rows in by_resource.items():
        deltas = np.stack([r["delta_body"] for r in rows])
        mean_delta = deltas.mean(axis=0)
        if mode == "consequence":
            cluster = int(nearest_centers(mean_delta[None, :], centers)[0])
        elif mode == "shuffled_consequence":
            cluster = None  # assigned after all means are collected
        elif mode == "random":
            cluster = int(np.random.randint(0, centers.shape[0]))
        elif mode == "surface":
            cluster = None
        else:
            raise ValueError(mode)
        catalog[rid] = {
            "resource_id": rid,
            "function_idx": resource_function(rid),
            "variant_idx": resource_variant(rid),
            "mean_delta": mean_delta,
            "cluster": cluster,
        }
    if mode == "shuffled_consequence":
        rids = sorted(catalog)
        means = [catalog[r]["mean_delta"].copy() for r in rids]
        np.random.shuffle(means)
        for rid, mean_delta in zip(rids, means):
            catalog[rid]["cluster"] = int(nearest_centers(mean_delta[None, :], centers)[0])
    if mode == "surface":
        # Fit surface clusters on seen resources only, then assign heldout by
        # nearest surface center. Since surfaces are random, this should not
        # carry functional generalization.
        seen_rids = [resource_id(fn, var) for fn in range(N_FUNCTIONS) for var in [0, 1]]
        sx = surface_table[seen_rids]
        sfit = kmeans_fit(sx, centers.shape[0], n_init=12, max_iter=80)
        held_rids = sorted(catalog)
        slabels = nearest_centers(surface_table[held_rids], sfit["centers"])
        for rid, lab in zip(held_rids, slabels):
            catalog[rid]["cluster"] = int(lab)
    return catalog


def evaluate_task(catalog, centers, eval_episodes, heldout_only=True, shuffle_categories=False, body_blind=False):
    _, fn_to_cluster = cluster_function_map(centers)
    clusters = [catalog[rid]["cluster"] for rid in sorted(catalog)]
    shuffled_clusters = clusters.copy()
    if shuffle_categories:
        np.random.shuffle(shuffled_clusters)
        for rid, cl in zip(sorted(catalog), shuffled_clusters):
            catalog = dict(catalog)
            catalog[rid] = dict(catalog[rid])
            catalog[rid]["cluster"] = int(cl)

    correct = 0
    rows = []
    for ep in range(eval_episodes):
        need = int(np.random.randint(0, N_FUNCTIONS))
        if body_blind:
            need_for_choice = int(np.random.randint(0, N_FUNCTIONS))
        else:
            need_for_choice = need
        if heldout_only:
            layout = [resource_id(fn, 2) for fn in np.random.permutation(N_FUNCTIONS)]
        else:
            layout = [resource_id(fn, int(np.random.randint(0, N_VARIANTS))) for fn in np.random.permutation(N_FUNCTIONS)]
        target_cluster = fn_to_cluster[need_for_choice]
        candidate = [rid for rid in layout if catalog[rid]["cluster"] == target_cluster]
        if candidate:
            choice = candidate[0]
        else:
            choice = layout[int(np.random.randint(0, len(layout)))]
        success = int(resource_function(choice) == need)
        correct += success
        rows.append(
            {
                "episode": ep,
                "need": NEEDS[need],
                "choice_function": FUNCTIONS[resource_function(choice)],
                "success": success,
                "heldout_only": int(heldout_only),
                "shuffle_categories": int(shuffle_categories),
                "body_blind": int(body_blind),
            }
        )
    return correct / max(eval_episodes, 1), rows


def run_seed(seed, cfg, output_dir):
    set_seed(seed)
    surface_table = make_surface_table()
    train_events = collect_events(cfg.train_events, cfg, variants_allowed=[0, 1])
    train_x = np.stack([e["delta_body"] for e in train_events])
    train_fn = np.asarray([e["function_idx"] for e in train_events], dtype=np.int64)
    selected_k, fit, k_rows = choose_k(train_x, cfg)
    labels = fit["labels"]
    centers = fit["centers"]
    train_alignment = majority_alignment(labels, train_fn, selected_k)

    catalog_events = collect_events(cfg.heldout_catalog_events, cfg, variants_allowed=[0, 1, 2])
    main_catalog = build_resource_catalog(catalog_events, centers, surface_table, "consequence")
    shuffled_catalog = build_resource_catalog(catalog_events, centers, surface_table, "shuffled_consequence")
    random_catalog = build_resource_catalog(catalog_events, centers, surface_table, "random")
    surface_catalog = build_resource_catalog(catalog_events, centers, surface_table, "surface")

    def assignment_acc(catalog):
        good, total = 0, 0
        cluster_to_fn, _ = cluster_function_map(centers)
        for rid, row in catalog.items():
            if resource_variant(rid) != 2:
                continue
            pred_fn = int(cluster_to_fn[int(row["cluster"])])
            good += int(pred_fn == int(row["function_idx"]))
            total += 1
        return good / max(total, 1)

    conditions = {
        "consequence_main": main_catalog,
        "shuffled_consequence_control": shuffled_catalog,
        "random_category_control": random_catalog,
        "surface_only_control": surface_catalog,
    }
    summary_rows = []
    episode_rows = []
    for cond, catalog in conditions.items():
        heldout_success, rows = evaluate_task(catalog, centers, cfg.eval_episodes, heldout_only=True)
        mixed_success, rows2 = evaluate_task(catalog, centers, cfg.eval_episodes, heldout_only=False)
        cat_shuffle_success, _ = evaluate_task(catalog, centers, cfg.eval_episodes, heldout_only=True, shuffle_categories=True)
        body_blind_success, _ = evaluate_task(catalog, centers, cfg.eval_episodes, heldout_only=True, body_blind=True)
        summary_rows.append(
            {
                "seed": seed,
                "condition": cond,
                "selected_k": selected_k,
                "train_alignment": train_alignment,
                "heldout_assignment_accuracy": assignment_acc(catalog),
                "heldout_task_success": heldout_success,
                "mixed_task_success": mixed_success,
                "category_shuffle_success": cat_shuffle_success,
                "body_blind_success": body_blind_success,
            }
        )
        for r in rows[: min(200, len(rows))]:
            r["seed"] = seed
            r["condition"] = cond
            episode_rows.append(r)

    discovery_rows = []
    for row in k_rows:
        out = dict(row)
        out["seed"] = seed
        discovery_rows.append(out)
    catalog_rows = []
    cluster_to_fn, _ = cluster_function_map(centers)
    for cond, catalog in conditions.items():
        for rid, row in catalog.items():
            catalog_rows.append(
                {
                    "seed": seed,
                    "condition": cond,
                    "resource_id": rid,
                    "true_function": FUNCTIONS[row["function_idx"]],
                    "variant": VARIANTS[row["variant_idx"]],
                    "assigned_cluster": int(row["cluster"]),
                    "cluster_pred_function": FUNCTIONS[int(cluster_to_fn[int(row["cluster"])])],
                    "correct": int(int(cluster_to_fn[int(row["cluster"])]) == int(row["function_idx"])),
                    "delta_body": json.dumps([float(x) for x in row["mean_delta"]]),
                }
            )
    return summary_rows, discovery_rows, catalog_rows, episode_rows


def write_csv(path, rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def mean_for(rows, condition, field):
    vals = [float(r[field]) for r in rows if r["condition"] == condition]
    return float(np.mean(vals)) if vals else 0.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="pilot", choices=["smoke", "pilot", "full"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    parser.add_argument("--output_dir", default="results_grid_v231_heldout_resource_generalization")
    args = parser.parse_args()

    cfg = get_mode_config(args.mode)
    os.makedirs(args.output_dir, exist_ok=True)
    all_summary, all_discovery, all_catalog, all_episodes = [], [], [], []
    for seed in args.seeds:
        s, d, c, e = run_seed(seed, cfg, args.output_dir)
        all_summary.extend(s)
        all_discovery.extend(d)
        all_catalog.extend(c)
        all_episodes.extend(e)

    write_csv(os.path.join(args.output_dir, "summary_by_seed_condition.csv"), all_summary)
    write_csv(os.path.join(args.output_dir, "cluster_selection_by_seed.csv"), all_discovery)
    write_csv(os.path.join(args.output_dir, "heldout_catalog_assignments.csv"), all_catalog)
    write_csv(os.path.join(args.output_dir, "sample_eval_episodes.csv"), all_episodes)

    aggregate = []
    for cond in sorted(set(r["condition"] for r in all_summary)):
        rows = [r for r in all_summary if r["condition"] == cond]
        aggregate.append(
            {
                "condition": cond,
                "n_seeds": len(rows),
                "selected_k_values": json.dumps([int(r["selected_k"]) for r in rows]),
                "train_alignment_mean": float(np.mean([r["train_alignment"] for r in rows])),
                "heldout_assignment_accuracy_mean": float(np.mean([r["heldout_assignment_accuracy"] for r in rows])),
                "heldout_task_success_mean": float(np.mean([r["heldout_task_success"] for r in rows])),
                "mixed_task_success_mean": float(np.mean([r["mixed_task_success"] for r in rows])),
                "category_shuffle_success_mean": float(np.mean([r["category_shuffle_success"] for r in rows])),
                "body_blind_success_mean": float(np.mean([r["body_blind_success"] for r in rows])),
            }
        )
    write_csv(os.path.join(args.output_dir, "aggregate_metrics.csv"), aggregate)

    selected_ks = [int(r["selected_k"]) for r in all_summary if r["condition"] == "consequence_main"]
    gate = {
        "mode": args.mode,
        "seeds": args.seeds,
        "Gate_1_Data_Complete": bool(all_summary and all_catalog),
        "Gate_2_K_Selected_Not_Hardcoded": bool(len(selected_ks) == len(args.seeds) and all(k == 4 for k in selected_ks)),
        "Gate_3_Heldout_Function_Assignment": mean_for(all_summary, "consequence_main", "heldout_assignment_accuracy") >= 0.85,
        "Gate_4_Heldout_Task_Generalization": mean_for(all_summary, "consequence_main", "heldout_task_success") >= 0.85,
        "Gate_5_Surface_Control_Fails": mean_for(all_summary, "surface_only_control", "heldout_task_success") <= 0.55,
        "Gate_6_Shuffled_Consequence_Control_Fails": mean_for(all_summary, "shuffled_consequence_control", "heldout_task_success") <= 0.55,
        "Gate_7_Category_Interface_Necessary": mean_for(all_summary, "consequence_main", "category_shuffle_success") <= 0.55,
        "main_heldout_assignment_mean": mean_for(all_summary, "consequence_main", "heldout_assignment_accuracy"),
        "main_heldout_success_mean": mean_for(all_summary, "consequence_main", "heldout_task_success"),
        "surface_control_success_mean": mean_for(all_summary, "surface_only_control", "heldout_task_success"),
        "shuffled_control_success_mean": mean_for(all_summary, "shuffled_consequence_control", "heldout_task_success"),
        "random_control_success_mean": mean_for(all_summary, "random_category_control", "heldout_task_success"),
        "category_shuffle_success_mean": mean_for(all_summary, "consequence_main", "category_shuffle_success"),
    }
    gate["Gate_8_Overall_Pass"] = all(v for k, v in gate.items() if k.startswith("Gate_") and k != "Gate_8_Overall_Pass")
    with open(os.path.join(args.output_dir, "v231_gate_result.json"), "w", encoding="utf-8") as f:
        json.dump(gate, f, indent=2, ensure_ascii=False)

    ledger = [
        "# V2.31 Held-Out Resource Functional Generalization",
        "",
        "Question: does the discovered category encode resource identity, or does it generalize by bodily consequence?",
        "",
        "Train resources: two seen surface variants per function.",
        "Held-out resources: one unseen surface variant per function.",
        "",
        "Controls: surface-only, shuffled consequence, random category, body-blind, category-shuffle.",
        "",
        "```json",
        json.dumps(gate, indent=2),
        "```",
    ]
    with open(os.path.join(args.output_dir, "v231_data_ledger.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(ledger))
    print(json.dumps(gate, indent=2))


if __name__ == "__main__":
    main()
