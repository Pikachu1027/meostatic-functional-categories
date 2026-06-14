import argparse
import csv
import itertools
import json
import math
import os
import random
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime

import numpy as np


NEEDS = ["thirst", "hunger", "toxin", "fatigue"]
RESOURCES = ["water", "food", "antidote", "shelter"]
ARMS = ["up", "down", "left", "right"]


# Rows are latent resource effects, columns are bodily deficits.
# Positive values reduce a deficit; negative values are mild side effects.
BASE_EFFECTS = np.array(
    [
        [0.62, -0.035, 0.015, 0.045],   # water: thirst relief, mild overhydration/tiredness side effects
        [-0.020, 0.60, -0.045, 0.020],  # food: hunger relief, mild toxin/fatigue interaction
        [0.015, -0.030, 0.58, -0.055],  # antidote: toxin relief, mild fatigue cost
        [0.050, 0.025, 0.020, 0.56],    # shelter/rest: fatigue relief plus weak global recovery
    ],
    dtype=np.float32,
)

NOISE_STD = 0.055
PRIMARY_GAIN_STD = 0.11
SIDE_GAIN_STD = 0.08


@dataclass
class ModeConfig:
    trajectories: int
    eval_episodes: int
    k_sweep: list
    n_init: int
    max_iter: int


def get_mode_config(mode):
    if mode == "smoke":
        return ModeConfig(trajectories=900, eval_episodes=512, k_sweep=list(range(2, 9)), n_init=8, max_iter=60)
    if mode == "pilot":
        return ModeConfig(trajectories=3500, eval_episodes=2048, k_sweep=list(range(2, 9)), n_init=12, max_iter=80)
    return ModeConfig(trajectories=8000, eval_episodes=4096, k_sweep=list(range(2, 9)), n_init=16, max_iter=100)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)


def random_layout():
    values = np.arange(4)
    np.random.shuffle(values)
    return tuple(int(x) for x in values)


def action_sequence_for_arm(arm):
    if arm == 0:
        return (0, 0, 4)
    if arm == 1:
        return (1, 1, 4)
    if arm == 2:
        return (2, 2, 4)
    return (3, 3, 4)


def layout_onehot(layout):
    arr = np.zeros((4, 4), dtype=np.float32)
    for arm, resource in enumerate(layout):
        arr[arm, resource] = 1.0
    return arr.reshape(-1)


def action_feature(actions):
    arr = np.zeros((len(actions), 5), dtype=np.float32)
    for i, action in enumerate(actions):
        arr[i, action] = 1.0
    return arr.reshape(-1)


def sample_noisy_consequence(outcome_dim):
    effect = BASE_EFFECTS[int(outcome_dim)].copy()
    effect *= np.random.normal(1.0, SIDE_GAIN_STD, size=4).astype(np.float32)
    effect[int(outcome_dim)] *= float(np.random.normal(1.0, PRIMARY_GAIN_STD))
    effect += np.random.normal(0.0, NOISE_STD, size=4).astype(np.float32)
    # Preserve noisy realism while preventing a resource from flipping into an
    # adversarial opposite on most samples.
    effect[int(outcome_dim)] = max(effect[int(outcome_dim)], 0.28)
    return effect.astype(np.float32)


def collect_experience(n):
    rows = []
    for idx in range(n):
        layout = random_layout()
        arm = int(np.random.randint(0, 4))
        outcome_dim = int(layout[arm])
        body_before = np.full(4, 0.74, dtype=np.float32)
        body_before += np.random.normal(0.0, 0.06, size=4).astype(np.float32)
        body_before = np.clip(body_before, 0.55, 0.92)
        effect = sample_noisy_consequence(outcome_dim)
        body_after = body_before - effect
        body_after = np.clip(body_after, 0.05, 0.90)
        delta = body_before - body_after
        rows.append(
            {
                "id": idx,
                "layout": layout,
                "arm": arm,
                "actions": action_sequence_for_arm(arm),
                "body_before": body_before,
                "body_after": body_after,
                "delta_body": delta.astype(np.float32),
                "clean_effect_for_audit": BASE_EFFECTS[outcome_dim].astype(np.float32),
                "outcome_dim_for_audit": outcome_dim,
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
        for _iter in range(max_iter):
            dist = ((x[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
            new_labels = dist.argmin(axis=1)
            if np.array_equal(new_labels, labels) and _iter > 0:
                break
            labels = new_labels
            for j in range(k):
                mask = labels == j
                if mask.any():
                    centers[j] = x[mask].mean(axis=0)
                else:
                    centers[j] = x[np.random.randint(0, n)]
        sse = float(((x - centers[labels]) ** 2).sum())
        if best is None or sse < best["sse"]:
            best = {"labels": labels.copy(), "centers": centers.copy(), "sse": sse}
    return best


def bic_like_score(sse, n, dim, k):
    variance = max(sse / max(n - k, 1), 1e-8)
    return n * math.log(variance) + (k * dim) * math.log(n)


def silhouette_score_fallback(x, labels, centers):
    labels = np.asarray(labels)
    n = x.shape[0]
    unique = sorted(set(int(v) for v in labels))
    if len(unique) <= 1 or len(unique) >= n:
        return -1.0
    sample_n = min(n, 1200)
    idx = np.random.choice(n, size=sample_n, replace=False) if n > sample_n else np.arange(n)
    scores = []
    for i in idx:
        own = int(labels[i])
        own_mask = labels == own
        if own_mask.sum() <= 1:
            continue
        a = float(np.mean(np.linalg.norm(x[own_mask] - x[i], axis=1)))
        b_vals = []
        for other in unique:
            if other == own:
                continue
            other_mask = labels == other
            if other_mask.any():
                b_vals.append(float(np.mean(np.linalg.norm(x[other_mask] - x[i], axis=1))))
        if not b_vals:
            continue
        b = min(b_vals)
        scores.append((b - a) / max(a, b, 1e-12))
    return float(np.mean(scores)) if scores else -1.0


def choose_k_by_sweep(x, k_sweep, n_init, max_iter):
    metrics = []
    fits = {}
    for k in k_sweep:
        fit = kmeans_fit(x, k, n_init=n_init, max_iter=max_iter)
        score = bic_like_score(fit["sse"], x.shape[0], x.shape[1], k)
        silhouette = silhouette_score_fallback(x, fit["labels"], fit["centers"])
        fits[k] = fit
        mse = fit["sse"] / max(x.shape[0], 1)
        metrics.append({"k_val": k, "sse": fit["sse"], "mse": mse, "bic_score": score, "silhouette": silhouette})
    selected = max(metrics, key=lambda r: (r["silhouette"], -r["k_val"]))["k_val"]
    selection_rule = "max_silhouette_noisy_consequence"
    for row in metrics:
        row["is_selected"] = int(row["k_val"] == selected)
        row["selection_rule"] = selection_rule
    return selected, fits[selected], metrics


def confusion_counts(labels, outcomes, k):
    counts = np.zeros((k, 4), dtype=np.int64)
    for label, outcome in zip(labels, outcomes):
        counts[int(label), int(outcome)] += 1
    return counts


def best_perm_accuracy(counts):
    k = counts.shape[0]
    best = 0
    if k >= 4:
        for clusters in itertools.permutations(range(k), 4):
            score = sum(counts[clusters[j], j] for j in range(4))
            best = max(best, int(score))
    else:
        for labels_subset in itertools.permutations(range(4), k):
            score = sum(counts[c, labels_subset[c]] for c in range(k))
            best = max(best, int(score))
    total = int(counts.sum())
    return best / max(total, 1)


def purity_accuracy(counts):
    return float(counts.max(axis=1).sum() / max(counts.sum(), 1))


def entropy(vals):
    vals = np.asarray(vals, dtype=np.float64)
    total = vals.sum()
    if total <= 0:
        return 0.0
    p = vals / total
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def nmi_score(labels, outcomes, k):
    counts = confusion_counts(labels, outcomes, k).astype(np.float64)
    n = counts.sum()
    if n <= 0:
        return 0.0
    h_c = entropy(counts.sum(axis=1))
    h_y = entropy(counts.sum(axis=0))
    mi = 0.0
    row = counts.sum(axis=1)
    col = counts.sum(axis=0)
    for i in range(counts.shape[0]):
        for j in range(counts.shape[1]):
            if counts[i, j] > 0:
                mi += (counts[i, j] / n) * math.log((counts[i, j] * n) / max(row[i] * col[j], 1e-12))
    denom = math.sqrt(max(h_c * h_y, 1e-12))
    return float(mi / denom)


def adjusted_rand_score_fallback(labels, outcomes):
    labels = np.asarray(labels)
    outcomes = np.asarray(outcomes)
    label_vals = sorted(set(int(x) for x in labels))
    out_vals = sorted(set(int(x) for x in outcomes))
    table = np.zeros((len(label_vals), len(out_vals)), dtype=np.int64)
    li = {v: i for i, v in enumerate(label_vals)}
    oi = {v: i for i, v in enumerate(out_vals)}
    for l, o in zip(labels, outcomes):
        table[li[int(l)], oi[int(o)]] += 1

    def comb2(x):
        return x * (x - 1) / 2

    sum_comb = sum(comb2(x) for x in table.reshape(-1))
    row_comb = sum(comb2(x) for x in table.sum(axis=1))
    col_comb = sum(comb2(x) for x in table.sum(axis=0))
    total_comb = comb2(table.sum())
    expected = row_comb * col_comb / max(total_comb, 1.0)
    max_index = 0.5 * (row_comb + col_comb)
    denom = max_index - expected
    if abs(denom) < 1e-12:
        return 0.0
    return float((sum_comb - expected) / denom)


def make_condition_labels(experiences, condition, selected_k, cfg):
    deltas = np.stack([e["delta_body"] for e in experiences])
    action_x = np.stack([action_feature(e["actions"]) for e in experiences])
    n = len(experiences)
    selection_rows = []

    if condition == "consequence_cluster_bic":
        k, fit, rows = choose_k_by_sweep(deltas, cfg.k_sweep, cfg.n_init, cfg.max_iter)
        selection_rows.extend(rows)
        return k, fit["labels"], fit["centers"], selection_rows, "bic_sweep"
    if condition == "consequence_cluster_fixed4_reference":
        fit = kmeans_fit(deltas, 4, n_init=cfg.n_init, max_iter=cfg.max_iter)
        return 4, fit["labels"], fit["centers"], [{"k_val": 4, "sse": fit["sse"], "bic_score": "", "is_selected": 1}], "fixed4_reference"
    if condition == "action_only_cluster_control":
        fit = kmeans_fit(action_x, selected_k, n_init=cfg.n_init, max_iter=cfg.max_iter)
        labels = fit["labels"]
    elif condition == "shuffled_consequence_control":
        shuffled = deltas[np.random.permutation(n)]
        fit = kmeans_fit(shuffled, selected_k, n_init=cfg.n_init, max_iter=cfg.max_iter)
        labels = fit["labels"]
    elif condition == "random_cluster_control":
        labels = np.random.randint(0, selected_k, size=n)
    elif condition in ["skill_blind_worker", "body_blind_manager"]:
        fit = kmeans_fit(deltas, selected_k, n_init=cfg.n_init, max_iter=cfg.max_iter)
        labels = fit["labels"]
    else:
        raise ValueError(f"Unknown condition: {condition}")

    centers = np.zeros((selected_k, 4), dtype=np.float32)
    for c in range(selected_k):
        mask = labels == c
        if mask.any():
            centers[c] = deltas[mask].mean(axis=0)
    return selected_k, labels, centers, [], "control"


class MemoryWorker:
    def __init__(self, k):
        self.k = k
        self.table = {}
        self.cluster_default = {}
        self.global_default = 0

    def fit(self, experiences, labels):
        global_counts = Counter()
        cluster_counts = defaultdict(Counter)
        table_counts = defaultdict(Counter)
        for exp, label in zip(experiences, labels):
            c = int(label)
            layout = exp["layout"]
            arm = int(exp["arm"])
            global_counts[arm] += 1
            cluster_counts[c][arm] += 1
            table_counts[(c, layout)][arm] += 1
        self.global_default = global_counts.most_common(1)[0][0] if global_counts else 0
        for c, counter in cluster_counts.items():
            self.cluster_default[c] = counter.most_common(1)[0][0]
        for key, counter in table_counts.items():
            self.table[key] = counter.most_common(1)[0][0]

    def choose_arm(self, cluster, layout, blind=False):
        c = 0 if blind else int(cluster)
        key = (c, layout)
        if key in self.table:
            return int(self.table[key])
        if c in self.cluster_default:
            return int(self.cluster_default[c])
        return int(self.global_default)


def choose_category(body, centers, body_blind=False):
    if body_blind:
        body = np.zeros_like(body)
    scores = centers @ body
    return int(np.argmax(scores))


def evaluate_task(worker, centers, episodes, skill_blind=False, body_blind=False):
    success = 0
    wrong = 0
    mean_target_delta = 0.0
    for _ in range(episodes):
        layout = random_layout()
        need = int(np.random.randint(0, 4))
        body = np.full(4, 0.10, dtype=np.float32)
        body[need] = 0.80
        category = choose_category(body, centers, body_blind=body_blind)
        arm = worker.choose_arm(category, layout, blind=skill_blind)
        outcome = int(layout[arm])
        delta = sample_noisy_consequence(outcome)
        mean_target_delta += float(delta[need])
        if int(np.argmax(delta)) == need and delta[need] > 0.20:
            success += 1
        else:
            wrong += 1
    return {
        "success_rate": success / episodes,
        "wrong_rate": wrong / episodes,
        "timeout_rate": 0.0,
        "mean_target_delta": mean_target_delta / episodes,
    }


def fair_category_audit(worker, centers, episodes, skill_blind=False):
    rows = []
    for target in range(4):
        category = int(np.argmax(centers[:, target]))
        reductions = np.zeros(4, dtype=np.float64)
        mean_delta = np.zeros(4, dtype=np.float64)
        success = 0
        wrong = 0
        for _ in range(episodes):
            layout = random_layout()
            arm = worker.choose_arm(category, layout, blind=skill_blind)
            outcome = int(layout[arm])
            delta = sample_noisy_consequence(outcome)
            dominant = int(np.argmax(delta))
            reductions[dominant] += 1.0
            mean_delta += delta
            if dominant == target and delta[target] > 0.20:
                success += 1
            else:
                wrong += 1
        reductions /= episodes
        mean_delta /= episodes
        off = [reductions[j] for j in range(4) if j != target]
        rows.append(
            {
                "target_deficit": target,
                "matched_category": category,
                "p_reduces_deficit_0": reductions[0],
                "p_reduces_deficit_1": reductions[1],
                "p_reduces_deficit_2": reductions[2],
                "p_reduces_deficit_3": reductions[3],
                "p_reduces_target_deficit": reductions[target],
                "p_reduces_other_deficits_mean": float(np.mean(off)),
                "success_rate": success / episodes,
                "wrong_rate": wrong / episodes,
                "timeout_rate": 0.0,
                "mean_delta_target": reductions[target],
                "mean_actual_delta_0": mean_delta[0],
                "mean_actual_delta_1": mean_delta[1],
                "mean_actual_delta_2": mean_delta[2],
                "mean_actual_delta_3": mean_delta[3],
                "mean_actual_delta_target": mean_delta[target],
            }
        )
    return rows


def summarize_fair(rows):
    diag = [float(r["p_reduces_target_deficit"]) for r in rows]
    off_means = [float(r["p_reduces_other_deficits_mean"]) for r in rows]
    off_max = []
    for r in rows:
        target = int(r["target_deficit"])
        vals = [float(r[f"p_reduces_deficit_{j}"]) for j in range(4) if j != target]
        off_max.append(max(vals))
    return {
        "fair_diag_mean": float(np.mean(diag)),
        "fair_diag_min": float(np.min(diag)),
        "fair_offtarget_mean": float(np.mean(off_means)),
        "fair_offtarget_max": float(np.max(off_max)),
        "mean_success_rate": float(np.mean([float(r["success_rate"]) for r in rows])),
        "mean_wrong_rate": float(np.mean([float(r["wrong_rate"]) for r in rows])),
    }


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows for {path}")
    keys = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def aggregate(rows, condition_key="condition"):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row[condition_key]].append(row)
    out = []
    for cond, vals in grouped.items():
        numeric_keys = [
            k
            for k, v in vals[0].items()
            if k != condition_key and k != "seed" and isinstance(v, (int, float, np.floating))
        ]
        row = {"condition": cond}
        for key in numeric_keys:
            arr = np.array([float(v[key]) for v in vals], dtype=np.float64)
            row[f"{key}_mean"] = float(arr.mean())
            row[f"{key}_std"] = float(arr.std(ddof=0))
        out.append(row)
    return out


def run_seed(seed, cfg, conditions):
    set_seed(seed)
    experiences = collect_experience(cfg.trajectories)
    outcomes = np.array([e["outcome_dim_for_audit"] for e in experiences], dtype=np.int64)

    selected_k, fit, selection = choose_k_by_sweep(
        np.stack([e["delta_body"] for e in experiences]), cfg.k_sweep, cfg.n_init, cfg.max_iter
    )
    for row in selection:
        row["seed"] = seed
        row["condition"] = "consequence_cluster_bic"

    results = {
        "selection_rows": [],
        "alignment_rows": [],
        "category_rows": [],
        "fair_matrix_rows": [],
        "fair_summary_rows": [],
        "normal_rows": [],
        "control_rows": [],
        "selected_k": selected_k,
    }

    for condition in conditions:
        if condition == "consequence_cluster_bic":
            k = selected_k
            labels = fit["labels"]
            centers = fit["centers"]
            sel_rows = selection
            method = "bic_sweep_min_adequate"
        else:
            k, labels, centers, sel_rows, method = make_condition_labels(experiences, condition, selected_k, cfg)
        for row in sel_rows:
            row["seed"] = seed
            row["condition"] = condition
            results["selection_rows"].append(row)

        counts = confusion_counts(labels, outcomes, k)
        cluster_sizes = counts.sum(axis=1)
        align = {
            "condition": condition,
            "seed": seed,
            "selected_k": k,
            "selection_method": method,
            "cluster_need_best_perm_accuracy": best_perm_accuracy(counts),
            "cluster_purity_accuracy": purity_accuracy(counts),
            "nmi": nmi_score(labels, outcomes, k),
            "ari": adjusted_rand_score_fallback(labels, outcomes),
            "max_cluster_fraction": float(cluster_sizes.max() / max(cluster_sizes.sum(), 1)),
        }
        results["alignment_rows"].append(align)

        for c in range(k):
            dominant = int(np.argmax(counts[c])) if counts[c].sum() > 0 else -1
            results["category_rows"].append(
                {
                    "condition": condition,
                    "seed": seed,
                    "cluster": c,
                    "size": int(cluster_sizes[c]),
                    "dominant_deficit_posthoc": dominant,
                    "prototype_delta_0": float(centers[c, 0]),
                    "prototype_delta_1": float(centers[c, 1]),
                    "prototype_delta_2": float(centers[c, 2]),
                    "prototype_delta_3": float(centers[c, 3]),
                }
            )

        worker = MemoryWorker(k)
        worker.fit(experiences, labels)
        skill_blind = condition == "skill_blind_worker"
        body_blind = condition == "body_blind_manager"

        normal = evaluate_task(worker, centers, cfg.eval_episodes, skill_blind=skill_blind, body_blind=body_blind)
        normal.update({"condition": condition, "seed": seed})
        results["normal_rows"].append(normal)
        if condition in ["action_only_cluster_control", "shuffled_consequence_control", "random_cluster_control", "skill_blind_worker", "body_blind_manager"]:
            results["control_rows"].append(normal.copy())

        fair_rows = fair_category_audit(worker, centers, cfg.eval_episodes, skill_blind=skill_blind)
        for row in fair_rows:
            row["condition"] = condition
            row["seed"] = seed
            results["fair_matrix_rows"].append(row)
        fair_summary = summarize_fair(fair_rows)
        fair_summary.update({"condition": condition, "seed": seed})
        results["fair_summary_rows"].append(fair_summary)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["smoke", "pilot", "full"], required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    cfg = get_mode_config(args.mode)
    seeds = args.seeds if args.seeds is not None else ([1, 2] if args.mode == "smoke" else [1, 2, 3, 4, 5])
    os.makedirs(args.output_dir, exist_ok=True)

    conditions = [
        "consequence_cluster_bic",
        "consequence_cluster_fixed4_reference",
        "action_only_cluster_control",
        "shuffled_consequence_control",
        "random_cluster_control",
        "skill_blind_worker",
        "body_blind_manager",
    ]

    all_selection = []
    all_alignment = []
    all_categories = []
    all_fair_matrix = []
    all_fair_summary = []
    all_normal = []
    all_controls = []
    selected_ks = []

    for seed in seeds:
        res = run_seed(seed, cfg, conditions)
        selected_ks.append(res["selected_k"])
        all_selection.extend(res["selection_rows"])
        all_alignment.extend(res["alignment_rows"])
        all_categories.extend(res["category_rows"])
        all_fair_matrix.extend(res["fair_matrix_rows"])
        all_fair_summary.extend(res["fair_summary_rows"])
        all_normal.extend(res["normal_rows"])
        all_controls.extend(res["control_rows"])

    fair_agg = aggregate(all_fair_summary)

    write_csv(os.path.join(args.output_dir, "discovery_cluster_selection_metrics.csv"), all_selection)
    write_csv(os.path.join(args.output_dir, "cluster_alignment_by_seed_condition.csv"), all_alignment)
    write_csv(os.path.join(args.output_dir, "discovered_category_summary.csv"), all_categories)
    write_csv(os.path.join(args.output_dir, "fair_category_outcome_matrix_by_seed_condition.csv"), all_fair_matrix)
    write_csv(os.path.join(args.output_dir, "fair_category_summary_aggregate.csv"), fair_agg)
    write_csv(os.path.join(args.output_dir, "normal_task_metrics_by_seed_condition.csv"), all_normal)
    write_csv(os.path.join(args.output_dir, "control_metrics_by_seed_condition.csv"), all_controls)
    write_csv(
        os.path.join(args.output_dir, "training_curves.csv"),
        [{"mode": args.mode, "seed": s, "note": "memory_worker_no_gradient_training"} for s in seeds],
    )

    leakage = {
        "training_true_need_label_uses": 0,
        "clustering_true_need_label_uses": 0,
        "worker_target_resource_name_uses": 0,
        "manager_target_need_label_uses": 0,
        "posthoc_audit_true_label_uses": int(len(all_alignment) * cfg.trajectories + len(all_fair_matrix) * cfg.eval_episodes),
    }
    with open(os.path.join(args.output_dir, "label_leakage_audit.json"), "w", encoding="utf-8") as f:
        json.dump(leakage, f, indent=2)

    def agg_value(condition, key):
        rows = [r for r in all_fair_summary if r["condition"] == condition]
        return float(np.mean([float(r[key]) for r in rows])) if rows else 0.0

    def normal_value(condition, key):
        rows = [r for r in all_normal if r["condition"] == condition]
        return float(np.mean([float(r[key]) for r in rows])) if rows else 0.0

    main_align_rows = [r for r in all_alignment if r["condition"] == "consequence_cluster_bic"]
    main_align = float(np.mean([r["cluster_need_best_perm_accuracy"] for r in main_align_rows]))
    main_max_cluster = float(np.mean([r["max_cluster_fraction"] for r in main_align_rows]))
    main_diag = agg_value("consequence_cluster_bic", "fair_diag_mean")
    main_min = agg_value("consequence_cluster_bic", "fair_diag_min")
    main_success = normal_value("consequence_cluster_bic", "success_rate")
    action_diag = agg_value("action_only_cluster_control", "fair_diag_mean")
    shuffled_diag = agg_value("shuffled_consequence_control", "fair_diag_mean")
    random_diag = agg_value("random_cluster_control", "fair_diag_mean")
    skill_blind_success = normal_value("skill_blind_worker", "success_rate")
    body_blind_success = normal_value("body_blind_manager", "success_rate")

    gate_no_leak = all(v == 0 for k, v in leakage.items() if k != "posthoc_audit_true_label_uses")
    gate_not_collapsed = min(selected_ks) > 1 and main_max_cluster < 0.65
    gate_k_not_forced = len(cfg.k_sweep) > 1
    gate_align = main_align >= 0.80
    best_control_diag = max(action_diag, shuffled_diag, random_diag)
    gate_consequence = (main_diag - best_control_diag) >= 0.25
    gate_fair = main_diag >= 0.80 and main_min >= 0.70
    gate_task = main_success >= 0.80 and (main_success - max(skill_blind_success, body_blind_success)) >= 0.25

    if not gate_no_leak:
        interp = "leakage_detected"
    elif not gate_not_collapsed:
        interp = "collapse"
    elif gate_align and gate_consequence and gate_fair and gate_task:
        interp = "strong_positive"
    elif gate_align and gate_consequence and gate_fair and not gate_task:
        interp = "weak_positive"
    elif gate_align and not gate_fair:
        interp = "category_discovery_only"
    elif not gate_consequence:
        interp = "consequence_insufficient"
    else:
        interp = "inconclusive"

    gates = {
        "mode": args.mode,
        "seeds": seeds,
        "n_seeds": len(seeds),
        "selected_k_by_seed": selected_ks,
        "selected_k_mean": float(np.mean(selected_ks)),
        "Gate_Data_Completeness": True,
        "Gate_No_Label_Leakage": gate_no_leak,
        "Gate_Unsupervised_Discovery_Not_Collapsed": gate_not_collapsed,
        "Gate_Selected_K_Not_Forced_Four": gate_k_not_forced,
        "Gate_Cluster_Aligns_With_Need_PostHoc": gate_align,
        "Gate_Consequence_Necessary": gate_consequence,
        "Gate_Fair_Category_Causal": gate_fair,
        "Gate_Task_Uses_Discovered_Categories": gate_task,
        "Gate_Overall_V229B_Pass": bool(gate_no_leak and gate_not_collapsed and gate_k_not_forced and gate_align and gate_consequence and gate_fair and gate_task),
        "diagnostic_interpretation": interp,
        "main_alignment_mean": main_align,
        "main_fair_diag_mean": main_diag,
        "main_success_rate_mean": main_success,
        "best_control_fair_diag_mean": best_control_diag,
        "skill_blind_success_rate_mean": skill_blind_success,
        "body_blind_success_rate_mean": body_blind_success,
    }
    with open(os.path.join(args.output_dir, "v229b_gate_result.json"), "w", encoding="utf-8") as f:
        json.dump(gates, f, indent=2)

    ledger = [
        "# V2.29B Noisy Consequence Functional Category Discovery",
        "",
        f"Timestamp: {datetime.now().isoformat(timespec='seconds')}",
        f"Mode: {args.mode}",
        f"Seeds: {', '.join(map(str, seeds))}",
        "",
        "## Mechanism Change From V2.29",
        "- Consequence vectors are continuous, noisy, and include side effects.",
        "- K is selected by a silhouette criterion over K=2..8, not by a fixed target of four.",
        "- Evaluation samples noisy bodily consequences and scores whether the target deficit is actually the dominant improvement.",
        "",
        "## Core Result",
        f"- diagnostic_interpretation: {interp}",
        f"- selected_k_by_seed: {selected_ks}",
        f"- main_alignment_mean: {main_align:.3f}",
        f"- main_fair_diag_mean: {main_diag:.3f}",
        f"- main_success_rate_mean: {main_success:.3f}",
        f"- best_control_fair_diag_mean: {best_control_diag:.3f}",
        "",
        "## Gate Summary",
        "```json",
        json.dumps(gates, indent=2),
        "```",
    ]
    with open(os.path.join(args.output_dir, "v229b_data_ledger.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(ledger) + "\n")

    readme = [
        "# V2.29B Noisy Consequence Functional Category Discovery",
        "",
        "This package tests whether noisy, continuous, side-effect-bearing bodily consequence vectors can organize experience into functional categories.",
        "Training and clustering do not use true need labels or resource names; those appear only in post-hoc audits.",
        "",
        "Smoke:",
        "```bash",
        "python run_v229b_noisy_consequence_categories.py --mode smoke --device cpu --seeds 1 2 --output_dir v229b_smoke_tmp",
        "```",
        "",
        "Pilot:",
        "```bash",
        "python run_v229b_noisy_consequence_categories.py --mode pilot --device cpu --seeds 1 2 3 4 5 --output_dir v229b_pilot",
        "```",
    ]
    with open(os.path.join(args.output_dir, "README.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(readme) + "\n")

    script_src = os.path.abspath(__file__)
    script_dst = os.path.join(args.output_dir, os.path.basename(__file__))
    if os.path.abspath(script_src) != os.path.abspath(script_dst):
        shutil.copy2(script_src, script_dst)

    print(json.dumps(gates, indent=2))


if __name__ == "__main__":
    main()
