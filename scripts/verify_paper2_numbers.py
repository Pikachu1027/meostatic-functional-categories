from pathlib import Path
import csv
import json


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "paper2_functional_category_data"
OUT = ROOT / "docs" / "numeric_verification_regenerated.md"


def load_json(rel):
    return json.loads((DATA / rel).read_text(encoding="utf-8"))


def load_csv(rel):
    with (DATA / rel).open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def fmt(x):
    return f"{float(x):.3f}"


lines = []
lines.append("# Paper 2 Numeric Verification")
lines.append("")
lines.append("This file was regenerated directly from local JSON/CSV result files.")
lines.append("")

v226 = load_json("results_grid_v226_hindsight_affordance_replay/v226_gate_result.json")
lines.append("## Hindsight affordance replay")
lines.append("")
lines.append(f"- Random exploration success: {fmt(v226['mean_success_random_explore'])}")
lines.append(f"- Hindsight replay BC task success: {fmt(v226['mean_success_hindsight_bc'])}")
lines.append(f"- Hindsight replay iterative task success: {fmt(v226['mean_success_hindsight_iterative'])}")
lines.append(f"- Forced-option success, hindsight BC: {fmt(v226['worker_forced_option_success_hindsight_replay_bc'])}")
lines.append("")

v229 = load_json("results_grid_v229_unsupervised_functional_categories/v229_gate_result.json")
lines.append("## Unlabeled consequence category discovery")
lines.append("")
lines.append(f"- Selected K mean: {fmt(v229['selected_k_mean'])}")
lines.append(f"- Alignment mean: {fmt(v229['main_alignment_mean'])}")
lines.append(f"- Main success rate mean: {fmt(v229['main_success_rate_mean'])}")
lines.append(f"- Best control fair diagonal mean: {fmt(v229['best_control_fair_diag_mean'])}")
lines.append(f"- Skill-blind success rate mean: {fmt(v229['skill_blind_success_rate_mean'])}")
lines.append(f"- Body-blind success rate mean: {fmt(v229['body_blind_success_rate_mean'])}")
lines.append("")

v229b = load_json("results_grid_v229b_noisy_consequence_categories/v229b_gate_result.json")
lines.append("## Noisy consequence category discovery")
lines.append("")
lines.append(f"- Selected K mean: {fmt(v229b['selected_k_mean'])}")
lines.append(f"- Alignment mean: {fmt(v229b['main_alignment_mean'])}")
lines.append(f"- Main success rate mean: {fmt(v229b['main_success_rate_mean'])}")
lines.append(f"- Best control fair diagonal mean: {fmt(v229b['best_control_fair_diag_mean'])}")
lines.append(f"- Skill-blind success rate mean: {fmt(v229b['skill_blind_success_rate_mean'])}")
lines.append(f"- Body-blind success rate mean: {fmt(v229b['body_blind_success_rate_mean'])}")
lines.append("")

v231 = load_json("results_grid_v231_heldout_resource_generalization/v231_gate_result.json")
lines.append("## Held-out resource generalization")
lines.append("")
lines.append(f"- Held-out assignment mean: {fmt(v231['main_heldout_assignment_mean'])}")
lines.append(f"- Held-out task success mean: {fmt(v231['main_heldout_success_mean'])}")
lines.append(f"- Surface-only control success mean: {fmt(v231['surface_control_success_mean'])}")
lines.append(f"- Shuffled-consequence control success mean: {fmt(v231['shuffled_control_success_mean'])}")
lines.append(f"- Random-category control success mean: {fmt(v231['random_control_success_mean'])}")
lines.append(f"- Category-shuffle success mean: {fmt(v231['category_shuffle_success_mean'])}")
lines.append("")

v230 = load_json("results_grid_v230_neural_consequence_interface/v230_gate_result.json")
lines.append("## Neural consequence interface")
lines.append("")
lines.append(f"- Main neural success rate mean: {fmt(v230['main_success_rate_mean'])}")
lines.append(f"- Worker final accuracy mean: {fmt(v230['worker_final_acc_mean'])}")
lines.append(f"- Manager final accuracy mean: {fmt(v230['manager_final_acc_mean'])}")
lines.append(f"- Body-zero success rate mean: {fmt(v230['body_zero_success_rate_mean'])}")
lines.append(f"- Body-shuffle success rate mean: {fmt(v230['body_shuffle_success_rate_mean'])}")
lines.append(f"- Category-shuffle success rate mean: {fmt(v230['category_shuffle_success_rate_mean'])}")
lines.append("")

inter = load_csv("results_grid_v232_presubmission_strengthening/v232_interchange_by_seed.csv")
mean_source = sum(float(r["interchange_follows_source"]) for r in inter) / len(inter)
mean_base = sum(float(r["interchange_follows_base"]) for r in inter) / len(inter)
mean_random = sum(float(r["random_category_matches_source"]) for r in inter) / len(inter)
lines.append("## Interchange intervention")
lines.append("")
lines.append(f"- Interchange follows injected source mean: {mean_source:.3f}")
lines.append(f"- Interchange follows base state mean: {mean_base:.3f}")
lines.append(f"- Random category matches source mean: {mean_random:.3f}")
lines.append("")

vk = load_csv("results_grid_v232_presubmission_strengthening/v232_variable_k_aggregate.csv")
lines.append("## Variable-K audit")
lines.append("")
for row in vk:
    lines.append(
        f"- True deficits {int(float(row['true_deficits']))}: selected K mean {fmt(row['selected_k_mean'])}, "
        f"alignment mean {fmt(row['alignment_mean'])}"
    )
lines.append("")

deg = load_csv("results_grid_v232_presubmission_strengthening/v232_degradation_curve_aggregate.csv")
lines.append("## Consequence-noise degradation curve")
lines.append("")
lines.append("| Noise | Held-out success mean | SD | Alignment mean | Shuffled-label success mean |")
lines.append("|---:|---:|---:|---:|---:|")
for row in deg:
    lines.append(
        f"| {float(row['noise_scale']):.2f} | {fmt(row['heldout_success_mean'])} | "
        f"{fmt(row['heldout_success_sd'])} | {fmt(row['alignment_mean'])} | "
        f"{fmt(row['shuffled_label_success_mean'])} |"
    )
lines.append("")

OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(OUT)
