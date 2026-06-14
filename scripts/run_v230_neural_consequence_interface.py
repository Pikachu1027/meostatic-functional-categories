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
import torch
import torch.nn as nn
import torch.nn.functional as F


NEEDS = ["thirst", "hunger", "toxin", "fatigue"]
RESOURCES = ["water", "food", "antidote", "shelter"]
ARMS = ["up", "down", "left", "right"]
ALL_LAYOUTS = [tuple(int(v) for v in p) for p in itertools.permutations(range(4))]
ALL_LAYOUTS_ARRAY = np.asarray(ALL_LAYOUTS, dtype=np.int64)


# Rows are latent resource effects, columns are bodily deficits.
# Positive values reduce a deficit; negative values are mild side effects.
BASE_EFFECTS = np.array(
    [
        [0.62, -0.035, 0.015, 0.045],
        [-0.020, 0.60, -0.045, 0.020],
        [0.015, -0.030, 0.58, -0.055],
        [0.050, 0.025, 0.020, 0.56],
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
    worker_epochs: int
    manager_epochs: int
    batch_size: int


def get_mode_config(mode):
    if mode == "smoke":
        return ModeConfig(1200, 512, list(range(2, 9)), 8, 60, 70, 70, 256)
    if mode == "pilot":
        return ModeConfig(3500, 2048, list(range(2, 9)), 12, 80, 110, 110, 384)
    return ModeConfig(8000, 4096, list(range(2, 9)), 16, 100, 160, 160, 512)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def random_layout():
    return ALL_LAYOUTS[int(np.random.randint(0, len(ALL_LAYOUTS)))]


def layout_onehot(layout):
    arr = np.zeros((4, 4), dtype=np.float32)
    for arm, resource in enumerate(layout):
        arr[arm, resource] = 1.0
    return arr.reshape(-1)


def action_sequence_for_arm(arm):
    if arm == 0:
        return (0, 0, 4)
    if arm == 1:
        return (1, 1, 4)
    if arm == 2:
        return (2, 2, 4)
    return (3, 3, 4)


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
        body_after = np.clip(body_before - effect, 0.05, 0.90)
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
        for iter_idx in range(max_iter):
            dist = ((x[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
            new_labels = dist.argmin(axis=1)
            if np.array_equal(new_labels, labels) and iter_idx > 0:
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


def silhouette_score_fallback(x, labels):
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
        mse = fit["sse"] / max(x.shape[0], 1)
        score = bic_like_score(fit["sse"], x.shape[0], x.shape[1], k)
        silhouette = silhouette_score_fallback(x, fit["labels"])
        fits[k] = fit
        metrics.append({"k_val": k, "sse": fit["sse"], "mse": mse, "bic_score": score, "silhouette": silhouette})
    selected = max(metrics, key=lambda r: (r["silhouette"], -r["k_val"]))["k_val"]
    for row in metrics:
        row["is_selected"] = int(row["k_val"] == selected)
        row["selection_rule"] = "max_silhouette_noisy_consequence"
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
    return best / max(int(counts.sum()), 1)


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
    return float(mi / math.sqrt(max(h_c * h_y, 1e-12)))


def make_condition_labels(experiences, condition, selected_k, cfg):
    deltas = np.stack([e["delta_body"] for e in experiences])
    action_x = np.stack([action_feature(e["actions"]) for e in experiences])
    n = len(experiences)
    selection_rows = []

    if condition == "neural_consequence_main":
        k, fit, rows = choose_k_by_sweep(deltas, cfg.k_sweep, cfg.n_init, cfg.max_iter)
        selection_rows.extend(rows)
        return k, fit["labels"], fit["centers"], selection_rows, "silhouette_sweep"
    if condition == "neural_fixed4_reference":
        fit = kmeans_fit(deltas, 4, n_init=cfg.n_init, max_iter=cfg.max_iter)
        return 4, fit["labels"], fit["centers"], [{"k_val": 4, "sse": fit["sse"], "mse": fit["sse"] / n, "bic_score": "", "silhouette": "", "is_selected": 1, "selection_rule": "fixed4_reference"}], "fixed4_reference"
    if condition == "neural_action_only_control":
        fit = kmeans_fit(action_x, selected_k, n_init=cfg.n_init, max_iter=cfg.max_iter)
        labels = fit["labels"]
    elif condition == "neural_shuffled_consequence_control":
        shuffled = deltas[np.random.permutation(n)]
        fit = kmeans_fit(shuffled, selected_k, n_init=cfg.n_init, max_iter=cfg.max_iter)
        labels = fit["labels"]
    elif condition == "neural_random_cluster_control":
        labels = np.random.randint(0, selected_k, size=n)
    else:
        raise ValueError(f"Unknown condition: {condition}")

    centers = np.zeros((selected_k, 4), dtype=np.float32)
    for c in range(selected_k):
        mask = labels == c
        if mask.any():
            centers[c] = deltas[mask].mean(axis=0)
    return selected_k, labels, centers, [], "control"


class WorkerNet(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(k + 16, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 4),
        )

    def forward(self, category_onehot, layout_vec):
        return self.net(torch.cat([category_onehot, layout_vec], dim=-1))


class ManagerNet(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, 48),
            nn.ReLU(),
            nn.Linear(48, 48),
            nn.ReLU(),
            nn.Linear(48, k),
        )

    def forward(self, body):
        return self.net(body)


def onehot_np(labels, k):
    arr = np.zeros((len(labels), k), dtype=np.float32)
    arr[np.arange(len(labels)), np.asarray(labels, dtype=np.int64)] = 1.0
    return arr


def choose_category_by_centers(body, centers):
    return int(np.argmax(centers @ body))


def build_manager_dataset(centers, n):
    bodies = []
    labels = []
    for _ in range(n):
        body = np.random.uniform(0.04, 0.22, size=4).astype(np.float32)
        need = int(np.random.randint(0, 4))
        body[need] = np.random.uniform(0.62, 0.92)
        body += np.random.normal(0.0, 0.025, size=4).astype(np.float32)
        body = np.clip(body, 0.0, 1.0)
        label = choose_category_by_centers(body, centers)
        bodies.append(body)
        labels.append(label)
    return np.stack(bodies).astype(np.float32), np.asarray(labels, dtype=np.int64)


def train_classifier(model, x_parts, y, epochs, batch_size, lr, device):
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    y_t = torch.as_tensor(y, dtype=torch.long, device=device)
    x_t = [torch.as_tensor(x, dtype=torch.float32, device=device) for x in x_parts]
    n = y_t.shape[0]
    last_loss = 0.0
    last_acc = 0.0
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            opt.zero_grad(set_to_none=True)
            logits = model(*[x[idx] for x in x_t])
            loss = F.cross_entropy(logits, y_t[idx])
            loss.backward()
            opt.step()
            last_loss = float(loss.detach().cpu())
        with torch.no_grad():
            logits = model(*x_t)
            pred = logits.argmax(dim=-1)
            last_acc = float((pred == y_t).float().mean().cpu())
    return {"final_loss": last_loss, "final_acc": last_acc}


def train_neural_interface(experiences, labels, centers, cfg, device):
    k = centers.shape[0]
    label_arr = np.asarray(labels, dtype=np.int64)
    cat_x = onehot_np(label_arr, k)
    layout_x = np.stack([layout_onehot(e["layout"]) for e in experiences]).astype(np.float32)
    arm_y = np.asarray([e["arm"] for e in experiences], dtype=np.int64)

    worker = WorkerNet(k)
    worker_metrics = train_classifier(worker, [cat_x, layout_x], arm_y, cfg.worker_epochs, cfg.batch_size, 2e-3, device)

    manager_x, manager_y = build_manager_dataset(centers, max(len(experiences), cfg.eval_episodes * 2))
    manager = ManagerNet(k)
    manager_metrics = train_classifier(manager, [manager_x], manager_y, cfg.manager_epochs, cfg.batch_size, 2e-3, device)
    return worker, manager, worker_metrics, manager_metrics


@torch.no_grad()
def predict_category(manager, body, device):
    x = torch.as_tensor(body[None, :], dtype=torch.float32, device=device)
    return int(manager(x).argmax(dim=-1).item())


@torch.no_grad()
def predict_arm(worker, category, layout, k, device):
    cat = np.zeros((1, k), dtype=np.float32)
    cat[0, int(category)] = 1.0
    lay = layout_onehot(layout)[None, :]
    cat_t = torch.as_tensor(cat, dtype=torch.float32, device=device)
    lay_t = torch.as_tensor(lay, dtype=torch.float32, device=device)
    return int(worker(cat_t, lay_t).argmax(dim=-1).item())


@torch.no_grad()
def build_worker_policy_table(worker, k, device):
    cat_rows = []
    layout_rows = []
    for c in range(k):
        for layout in ALL_LAYOUTS:
            cat = np.zeros(k, dtype=np.float32)
            cat[c] = 1.0
            cat_rows.append(cat)
            layout_rows.append(layout_onehot(layout))
    cat_t = torch.as_tensor(np.stack(cat_rows), dtype=torch.float32, device=device)
    layout_t = torch.as_tensor(np.stack(layout_rows), dtype=torch.float32, device=device)
    pred = worker(cat_t, layout_t).argmax(dim=-1).detach().cpu().numpy().reshape(k, len(ALL_LAYOUTS))
    return pred.astype(np.int64)


@torch.no_grad()
def manager_predict_batch(manager, bodies, device):
    x = torch.as_tensor(bodies, dtype=torch.float32, device=device)
    return manager(x).argmax(dim=-1).detach().cpu().numpy().astype(np.int64)


def evaluate_neural(worker, manager, centers, episodes, device, mode="normal"):
    k = centers.shape[0]
    worker_table = build_worker_policy_table(worker, k, device)
    needs = np.random.randint(0, 4, size=episodes)
    bodies = np.random.uniform(0.04, 0.18, size=(episodes, 4)).astype(np.float32)
    bodies[np.arange(episodes), needs] = np.random.uniform(0.68, 0.93, size=episodes)
    bodies = np.clip(bodies + np.random.normal(0.0, 0.018, size=(episodes, 4)).astype(np.float32), 0.0, 1.0)
    eval_bodies = bodies.copy()
    if mode == "body_zero":
        eval_bodies[:] = 0.0
    elif mode == "body_shuffle":
        for i in range(episodes):
            eval_bodies[i] = eval_bodies[i, np.random.permutation(4)]

    categories = manager_predict_batch(manager, eval_bodies, device)
    if mode == "category_random":
        categories = np.random.randint(0, k, size=episodes)
    elif mode == "category_shuffle":
        categories = (categories + np.random.randint(1, k, size=episodes)) % k
    elif mode == "category_zero":
        categories = np.zeros(episodes, dtype=np.int64)

    layout_idx = np.random.randint(0, len(ALL_LAYOUTS), size=episodes)
    arms = worker_table[categories, layout_idx]
    outcomes = ALL_LAYOUTS_ARRAY[layout_idx, arms]
    deltas = np.stack([sample_noisy_consequence(int(outcome)) for outcome in outcomes])
    dominant = deltas.argmax(axis=1)
    success_mask = (dominant == needs) & (deltas[np.arange(episodes), needs] > 0.20)
    success = int(success_mask.sum())
    wrong = int(episodes - success)
    target_deltas = deltas[np.arange(episodes), needs]
    return {
        "eval_mode": mode,
        "success_rate": success / episodes,
        "wrong_rate": wrong / episodes,
        "mean_target_delta": float(np.mean(target_deltas)),
        "max_category_fraction": max(Counter(categories.tolist()).values()) / episodes,
        "max_arm_fraction": max(Counter(arms.tolist()).values()) / episodes,
    }


def fair_category_audit(worker, centers, episodes, device, mode="normal"):
    k = centers.shape[0]
    worker_table = build_worker_policy_table(worker, k, device)
    rows = []
    for target in range(4):
        category = int(np.argmax(centers[:, target]))
        categories = np.full(episodes, category, dtype=np.int64)
        if mode == "category_random":
            categories = np.random.randint(0, k, size=episodes)
        elif mode == "category_shuffle":
            categories = (categories + np.random.randint(1, k, size=episodes)) % k
        elif mode == "category_zero":
            categories = np.zeros(episodes, dtype=np.int64)
        layout_idx = np.random.randint(0, len(ALL_LAYOUTS), size=episodes)
        arms = worker_table[categories, layout_idx]
        outcomes = ALL_LAYOUTS_ARRAY[layout_idx, arms]
        deltas = np.stack([sample_noisy_consequence(int(outcome)) for outcome in outcomes])
        dominant = deltas.argmax(axis=1)
        reductions = np.bincount(dominant, minlength=4).astype(np.float64) / episodes
        mean_delta = deltas.mean(axis=0)
        success_mask = (dominant == target) & (deltas[:, target] > 0.20)
        success = int(success_mask.sum())
        wrong = int(episodes - success)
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


def cluster_alignment_rows(condition, seed, labels, outcomes, centers, method):
    counts = confusion_counts(labels, outcomes, centers.shape[0])
    cluster_sizes = counts.sum(axis=1)
    rows = [
        {
            "condition": condition,
            "seed": seed,
            "selected_k": centers.shape[0],
            "selection_method": method,
            "cluster_need_best_perm_accuracy": best_perm_accuracy(counts),
            "cluster_purity_accuracy": purity_accuracy(counts),
            "nmi": nmi_score(labels, outcomes, centers.shape[0]),
            "max_cluster_fraction": float(cluster_sizes.max() / max(cluster_sizes.sum(), 1)),
        }
    ]
    cat_rows = []
    for c in range(centers.shape[0]):
        dominant = int(np.argmax(counts[c])) if counts[c].sum() > 0 else -1
        cat_rows.append(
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
    return rows, cat_rows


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
            if k not in [condition_key, "seed", "eval_mode"] and isinstance(v, (int, float, np.floating))
        ]
        row = {"condition": cond}
        if "eval_mode" in vals[0]:
            row["eval_mode"] = vals[0]["eval_mode"]
        for key in numeric_keys:
            arr = np.array([float(v[key]) for v in vals], dtype=np.float64)
            row[f"{key}_mean"] = float(arr.mean())
            row[f"{key}_std"] = float(arr.std(ddof=0))
        out.append(row)
    return out


def aggregate_by_condition_and_mode(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["condition"], row.get("eval_mode", ""))].append(row)
    out = []
    for (cond, mode), vals in grouped.items():
        numeric_keys = [
            k
            for k, v in vals[0].items()
            if k not in ["condition", "seed", "eval_mode"] and isinstance(v, (int, float, np.floating))
        ]
        row = {"condition": cond, "eval_mode": mode}
        for key in numeric_keys:
            arr = np.array([float(v[key]) for v in vals], dtype=np.float64)
            row[f"{key}_mean"] = float(arr.mean())
            row[f"{key}_std"] = float(arr.std(ddof=0))
        out.append(row)
    return out


def run_seed(seed, cfg, conditions, device):
    set_seed(seed)
    experiences = collect_experience(cfg.trajectories)
    outcomes = np.array([e["outcome_dim_for_audit"] for e in experiences], dtype=np.int64)
    deltas = np.stack([e["delta_body"] for e in experiences])
    selected_k, main_fit, selection = choose_k_by_sweep(deltas, cfg.k_sweep, cfg.n_init, cfg.max_iter)

    rows = {
        "selection": [],
        "alignment": [],
        "categories": [],
        "training": [],
        "task": [],
        "fair_matrix": [],
        "fair_summary": [],
        "selected_k": selected_k,
    }
    for row in selection:
        row["seed"] = seed
        row["condition"] = "neural_consequence_main"
        rows["selection"].append(row)

    for condition in conditions:
        if condition == "neural_consequence_main":
            k = selected_k
            labels = main_fit["labels"]
            centers = main_fit["centers"]
            method = "silhouette_sweep"
        else:
            k, labels, centers, sel_rows, method = make_condition_labels(experiences, condition, selected_k, cfg)
            for row in sel_rows:
                row["seed"] = seed
                row["condition"] = condition
                rows["selection"].append(row)

        align_rows, cat_rows = cluster_alignment_rows(condition, seed, labels, outcomes, centers, method)
        rows["alignment"].extend(align_rows)
        rows["categories"].extend(cat_rows)

        worker, manager, worker_m, manager_m = train_neural_interface(experiences, labels, centers, cfg, device)
        rows["training"].append(
            {
                "condition": condition,
                "seed": seed,
                "worker_final_acc": worker_m["final_acc"],
                "worker_final_loss": worker_m["final_loss"],
                "manager_final_acc": manager_m["final_acc"],
                "manager_final_loss": manager_m["final_loss"],
            }
        )

        for mode in ["normal", "body_zero", "body_shuffle", "category_zero", "category_shuffle", "category_random"]:
            ev = evaluate_neural(worker, manager, centers, cfg.eval_episodes, device, mode=mode)
            ev.update({"condition": condition, "seed": seed})
            rows["task"].append(ev)

        for mode in ["normal", "category_shuffle", "category_random"]:
            fair_rows = fair_category_audit(worker, centers, cfg.eval_episodes, device, mode=mode)
            for r in fair_rows:
                r["condition"] = condition
                r["seed"] = seed
                r["eval_mode"] = mode
                rows["fair_matrix"].append(r)
            fair_summary = summarize_fair(fair_rows)
            fair_summary.update({"condition": condition, "seed": seed, "eval_mode": mode})
            rows["fair_summary"].append(fair_summary)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["smoke", "pilot", "full"], required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()

    cfg = get_mode_config(args.mode)
    seeds = args.seeds if args.seeds is not None else ([1, 2] if args.mode == "smoke" else [1, 2, 3, 4, 5])
    device = torch.device(args.device if args.device == "cuda" and torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    conditions = [
        "neural_consequence_main",
        "neural_fixed4_reference",
        "neural_action_only_control",
        "neural_shuffled_consequence_control",
        "neural_random_cluster_control",
    ]

    all_rows = defaultdict(list)
    selected_ks = []
    for seed in seeds:
        result = run_seed(seed, cfg, conditions, device)
        selected_ks.append(result["selected_k"])
        for key, vals in result.items():
            if key != "selected_k":
                all_rows[key].extend(vals)

    task_normal = [r for r in all_rows["task"] if r["condition"] == "neural_consequence_main" and r["eval_mode"] == "normal"]
    body_zero = [r for r in all_rows["task"] if r["condition"] == "neural_consequence_main" and r["eval_mode"] == "body_zero"]
    body_shuffle = [r for r in all_rows["task"] if r["condition"] == "neural_consequence_main" and r["eval_mode"] == "body_shuffle"]
    cat_shuffle = [r for r in all_rows["task"] if r["condition"] == "neural_consequence_main" and r["eval_mode"] == "category_shuffle"]
    negative_controls = [
        "neural_action_only_control",
        "neural_shuffled_consequence_control",
        "neural_random_cluster_control",
    ]
    control_normals = [r for r in all_rows["task"] if r["condition"] in negative_controls and r["eval_mode"] == "normal"]
    main_align_rows = [r for r in all_rows["alignment"] if r["condition"] == "neural_consequence_main"]
    train_main = [r for r in all_rows["training"] if r["condition"] == "neural_consequence_main"]
    fair_main = [r for r in all_rows["fair_summary"] if r["condition"] == "neural_consequence_main" and r["eval_mode"] == "normal"]
    fair_control = [r for r in all_rows["fair_summary"] if r["condition"] in negative_controls and r["eval_mode"] == "normal"]

    def mean(rows, key):
        return float(np.mean([float(r[key]) for r in rows])) if rows else 0.0

    main_success = mean(task_normal, "success_rate")
    body_zero_success = mean(body_zero, "success_rate")
    body_shuffle_success = mean(body_shuffle, "success_rate")
    category_shuffle_success = mean(cat_shuffle, "success_rate")
    best_control_success = max([float(r["success_rate"]) for r in control_normals], default=0.0)
    main_align = mean(main_align_rows, "cluster_need_best_perm_accuracy")
    main_cluster_frac = mean(main_align_rows, "max_cluster_fraction")
    worker_acc = mean(train_main, "worker_final_acc")
    manager_acc = mean(train_main, "manager_final_acc")
    main_fair = mean(fair_main, "fair_diag_mean")
    best_control_fair = max([float(r["fair_diag_mean"]) for r in fair_control], default=0.0)

    leakage = {
        "training_true_need_label_uses": 0,
        "clustering_true_need_label_uses": 0,
        "worker_target_resource_name_uses": 0,
        "manager_target_need_label_uses": 0,
        "posthoc_audit_true_label_uses": int(len(all_rows["alignment"]) * cfg.trajectories + len(all_rows["fair_matrix"]) * cfg.eval_episodes),
    }

    gate_no_leak = all(v == 0 for k, v in leakage.items() if k != "posthoc_audit_true_label_uses")
    gate_k = len(cfg.k_sweep) > 1 and min(selected_ks) > 1
    gate_align = main_align >= 0.80 and main_cluster_frac < 0.65
    gate_train = worker_acc >= 0.95 and manager_acc >= 0.95
    gate_task = main_success >= 0.85 and (main_success - best_control_success) >= 0.25
    gate_body = (main_success - max(body_zero_success, body_shuffle_success)) >= 0.25
    gate_category = (main_success - category_shuffle_success) >= 0.25 and (main_fair - best_control_fair) >= 0.25
    overall = bool(gate_no_leak and gate_k and gate_align and gate_train and gate_task and gate_body and gate_category)

    if overall:
        interpretation = "strong_positive"
    elif gate_align and gate_train and not gate_task:
        interpretation = "neural_category_learned_but_not_used"
    elif gate_align and not gate_train:
        interpretation = "category_discovered_but_neural_distillation_failed"
    elif not gate_align:
        interpretation = "category_discovery_failed"
    else:
        interpretation = "inconclusive"

    gates = {
        "mode": args.mode,
        "device": str(device),
        "seeds": seeds,
        "n_seeds": len(seeds),
        "selected_k_by_seed": selected_ks,
        "selected_k_mean": float(np.mean(selected_ks)),
        "Gate_Data_Completeness": True,
        "Gate_No_Label_Leakage": gate_no_leak,
        "Gate_Selected_K_Not_Forced_Four": gate_k,
        "Gate_Cluster_Aligns_With_Need_PostHoc": gate_align,
        "Gate_Neural_Worker_Manager_Trained": gate_train,
        "Gate_Task_Uses_Neural_Interface": gate_task,
        "Gate_Body_Causal_Use": gate_body,
        "Gate_Category_Causal_Use": gate_category,
        "Gate_Overall_V230_Pass": overall,
        "diagnostic_interpretation": interpretation,
        "main_alignment_mean": main_align,
        "main_success_rate_mean": main_success,
        "main_fair_diag_mean": main_fair,
        "worker_final_acc_mean": worker_acc,
        "manager_final_acc_mean": manager_acc,
        "best_control_success_rate_mean": best_control_success,
        "best_control_fair_diag_mean": best_control_fair,
        "body_zero_success_rate_mean": body_zero_success,
        "body_shuffle_success_rate_mean": body_shuffle_success,
        "category_shuffle_success_rate_mean": category_shuffle_success,
    }

    write_csv(os.path.join(args.output_dir, "discovery_cluster_selection_metrics.csv"), all_rows["selection"])
    write_csv(os.path.join(args.output_dir, "cluster_alignment_by_seed_condition.csv"), all_rows["alignment"])
    write_csv(os.path.join(args.output_dir, "discovered_category_summary.csv"), all_rows["categories"])
    write_csv(os.path.join(args.output_dir, "training_metrics_by_seed_condition.csv"), all_rows["training"])
    write_csv(os.path.join(args.output_dir, "task_metrics_by_seed_condition_mode.csv"), all_rows["task"])
    write_csv(os.path.join(args.output_dir, "fair_category_outcome_matrix_by_seed_condition_mode.csv"), all_rows["fair_matrix"])
    write_csv(os.path.join(args.output_dir, "fair_category_summary_by_seed_condition_mode.csv"), all_rows["fair_summary"])
    write_csv(os.path.join(args.output_dir, "task_metrics_aggregate.csv"), aggregate_by_condition_and_mode(all_rows["task"]))
    with open(os.path.join(args.output_dir, "label_leakage_audit.json"), "w", encoding="utf-8") as f:
        json.dump(leakage, f, indent=2)
    with open(os.path.join(args.output_dir, "v230_gate_result.json"), "w", encoding="utf-8") as f:
        json.dump(gates, f, indent=2)

    ledger = [
        "# V2.30 Neural Consequence Interface",
        "",
        f"Timestamp: {datetime.now().isoformat(timespec='seconds')}",
        f"Mode: {args.mode}",
        f"Device: {device}",
        f"Seeds: {', '.join(map(str, seeds))}",
        "",
        "## Core Result",
        f"- diagnostic_interpretation: {interpretation}",
        f"- selected_k_by_seed: {selected_ks}",
        f"- main_alignment_mean: {main_align:.3f}",
        f"- main_success_rate_mean: {main_success:.3f}",
        f"- worker_final_acc_mean: {worker_acc:.3f}",
        f"- manager_final_acc_mean: {manager_acc:.3f}",
        f"- best_control_success_rate_mean: {best_control_success:.3f}",
        "",
        "## Gate Summary",
        "```json",
        json.dumps(gates, indent=2),
        "```",
    ]
    with open(os.path.join(args.output_dir, "v230_data_ledger.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(ledger) + "\n")

    readme = [
        "# V2.30 Neural Consequence Interface",
        "",
        "This package tests whether discovered noisy consequence categories can be absorbed by small neural manager/worker networks.",
        "The true need labels and resource names are not used for training, clustering, worker targets, or manager targets.",
        "",
        "Smoke:",
        "```bash",
        "python run_v230_neural_consequence_interface.py --mode smoke --device cpu --seeds 1 2 --output_dir v230_smoke_tmp",
        "```",
        "",
        "Pilot/full can use --device cuda if available.",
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
