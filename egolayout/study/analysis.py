"""Compute the completed HCI study from frozen records, without changing the platform."""
from pathlib import Path
from collections import Counter, defaultdict
import argparse
import csv
import hashlib
import itertools
import json
import math
import platform
from datetime import datetime, timezone

import numpy as np
import scipy
from scipy import stats

ROOT = Path(__file__).resolve().parent
from .study import score_trial
from .task_protocol import protocol_for, task_targets
from .reviewed_materials import digest

CONDITIONS = "ABCD"
LABELS = {"A": "Multi-view images", "B": "Bilingual description",
          "C": "Structured 3D layout", "D": "3D Gaussian Splatting"}
METRICS = {
    "relation_accuracy": ("空间关系正确率", "higher", "%", 100, "objective"),
    "position_axis_accuracy": ("位置码逐轴准确率", "higher", "%", 100, "objective"),
    "position_mae_placed": ("位置码 MAE（仅已摆放）", "lower", "code levels", 1, "objective"),
    "elapsed_seconds": ("限时任务用时", "lower", "s", 1, "objective"),
    "heading_accuracy_45": ("朝向准确率（≤45°）", "higher", "%", 100, "objective"),
    "heading_error_placed_degrees": ("朝向角误差（仅已摆放）", "lower", "degrees", 1, "objective"),
    "mental": ("脑力需求", "lower", "0–10", 1, "subjective"),
    "ease": ("易理解程度", "higher", "1–5", 1, "subjective"),
    "preference_rank": ("最终偏好名次", "lower", "1–4", 1, "subjective"),
    "temporal": ("时间压力", "lower", "0–10", 1, "subjective"),
    "performance": ("自评任务表现", "higher", "0–10", 1, "subjective"),
    "physical": ("体力需求", "lower", "0–10", 1, "subjective"),
    "adjustments_per_target": ("每个待摆放物体的调整事件数", "lower", "events/target", 1, "process"),
}
SUPPLEMENT = [
    "relation_accuracy_with_alignment", "position_mae_penalized",
    "position_object_exact", "heading_accuracy_exact", "heading_error_penalized",
    "mae_x", "mae_y", "mae_z", "placement_coverage", "heading_coverage",
    "timeout_rate", "adjustments", "undo", "reset",
]


def average(values):
    values = [float(value) for value in values if value is not None]
    return sum(values) / len(values) if values else None


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def holm(values):
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="stable")
    adjusted = np.maximum.accumulate(values[order] * np.arange(len(values), 0, -1))
    result = np.empty_like(values)
    result[order] = np.minimum(1, adjusted)
    return result


def sign(value):
    return int(value > 0) - int(value < 0)


def extra_metrics(trial, reference):
    targets = task_targets(trial, reference)
    answers = {obj["id"]: obj for obj in trial["objects"]}
    xyz = ("x", "y", "z")
    errors, penalized, angles, penalized_angles = [], [], [], []
    by_axis = {axis: [] for axis in xyz}
    exact_axes = exact_objects = angle_45 = exact_heading = eligible = 0
    for target in targets:
        pred = answers[target["id"]]
        placed = pred["position_code"] is not None
        if placed:
            axis_errors = [abs(pred["position_code"][axis] - target["position_code"][axis]) for axis in xyz]
            errors.extend(axis_errors)
            penalized.extend(axis_errors)
            exact_axes += sum(error == 0 for error in axis_errors)
            exact_objects += int(all(error == 0 for error in axis_errors))
            for axis, error in zip(xyz, axis_errors):
                by_axis[axis].append(error)
        else:
            penalized.extend([4, 4, 4])
        if target["heading_code"] is not None:
            eligible += 1
            if placed and pred["heading_code"] is not None:
                g, h = target["heading_code"], pred["heading_code"]
                dot = g["x"] * h["x"] + g["z"] * h["z"]
                cross = g["x"] * h["z"] - g["z"] * h["x"]
                angle = math.degrees(math.atan2(abs(cross), dot))
                angles.append(angle)
                penalized_angles.append(angle)
                angle_45 += int(angle <= 45 + 1e-9)
                exact_heading += int(angle <= 1e-9)
            else:
                penalized_angles.append(180)
    all_correct = 0
    all_total = 0
    strict_correct = strict_total = 0
    for a, b in itertools.combinations(reference["objects"], 2):
        for axis in xyz:
            all_total += 1
            expected = sign(a["position_code"][axis] - b["position_code"][axis])
            pa, pb = answers[a["id"]]["position_code"], answers[b["id"]]["position_code"]
            correct = pa is not None and pb is not None and sign(pa[axis] - pb[axis]) == expected
            all_correct += int(correct)
            if expected:
                strict_total += 1
                strict_correct += int(correct)
    official = score_trial(trial, reference, reference["relations"])
    assert strict_correct == official["correct_relations"]
    assert strict_total == official["relation_total"]
    assert average(errors) == official["position_mae_placed"]
    assert average(angles) == official["heading_error_placed_degrees"]
    return {
        **official,
        "position_axis_accuracy": exact_axes / (3 * len(targets)),
        "position_object_exact": exact_objects / len(targets),
        "position_mae_penalized": average(penalized),
        "heading_correct_45": angle_45, "heading_exact": exact_heading,
        "heading_error_penalized": average(penalized_angles),
        "relation_accuracy_with_alignment": all_correct / all_total,
        "all_relations_correct": all_correct, "all_relations_total": all_total,
        **{"mae_" + axis: average(by_axis[axis]) for axis in xyz},
    }


def load_records(data_dir):
    sessions = [json.loads(path.read_text()) for path in sorted((data_dir / "sessions").glob("*.json"))]
    sessions = [session for session in sessions if session["mode"] == "formal"]
    sessions.sort(key=lambda session: session["study_slot"])
    assert [session["study_slot"] for session in sessions] == ["P%02d" % i for i in range(1, 17)]
    trials, cells, feedback, issues = [], [], [], []
    scene_condition, block_condition, adjacencies = Counter(), Counter(), Counter()
    trial_ids = set()
    all_protocols = Counter()
    for session in sessions:
        slot = session["study_slot"]
        saved = session["records"]
        assert len(saved) == 20
        assert Counter(trial["stage"] for trial in saved) == Counter(practice=4, formal=16)
        assert session["current"]["trial_id"] == saved[-1]["trial_id"], "Do not count current again."
        formal = [trial for trial in saved if trial["stage"] == "formal"]
        assert Counter(trial["condition"] for trial in formal) == Counter(A=4, B=4, C=4, D=4)
        assert len({trial["scene_id"] for trial in formal}) == 16
        order = [next(trial["condition"] for trial in formal if trial["block"] == block) for block in range(1, 5)]
        adjacencies.update("".join(pair) for pair in zip(order, order[1:]))
        for block, condition in enumerate(order, 1):
            block_condition[(block, condition)] += 1
        for trial in formal:
            assert trial["trial_id"] not in trial_ids
            trial_ids.add(trial["trial_id"])
            assert trial["phase"] == "completed"
            assert trial["time_limit_seconds"] == 300
            assert 0 < trial["elapsed_seconds"] <= 300.001
            assert len({event["event_id"] for event in trial["events"]}) == len(trial["events"])
            reference = trial["reference_snapshot"]
            assert reference["sha256"] == digest({k: v for k, v in reference.items() if k != "sha256"})
            for obj in trial["objects"]:
                p = obj["position_code"]
                assert p is None or all(type(v) is int and -2 <= v <= 2 for v in p.values())
            protocol = protocol_for(trial)
            all_protocols[protocol] += 1
            if trial.get("reference_object_id"):
                anchor = next(obj for obj in reference["objects"] if obj["id"] == trial["reference_object_id"])
                answer = next(obj for obj in trial["objects"] if obj["id"] == anchor["id"])
                assert all(answer[key] == anchor[key] for key in ["position_code", "heading_code", "size_code"])
            scored = extra_metrics(trial, reference)
            row = {
                "participant": slot, "condition": trial["condition"], "scene_code": trial["scene_code"],
                "block": trial["block"], "within_block": trial["within_block"],
                "task_protocol": protocol, "material_revision": trial["material_revision"],
                **scored, **{key: trial["counts"][key] for key in ["adjustments", "undo", "reset"]},
                "ui_client_marker": ";".join(sorted({event["data"].get("view", "")
                    for event in trial["events"] if event["type"] == "page_visibility" and event["data"].get("view")})),
            }
            row["adjustments_per_target"] = row["adjustments"] / row["target_count"]
            trials.append(row)
            scene_condition[(row["scene_code"], row["condition"])] += 1
            if row["timed_out"] or row["placed_count"] < row["target_count"]:
                issues.append({key: row[key] for key in [
                    "participant", "condition", "scene_code", "timed_out", "elapsed_seconds", "placed_count", "target_count"]})
        rankings = session["feedback"]["ranking"]
        assert sorted(rankings) == list(CONDITIONS)
        assert session["feedback"]["preference"] == rankings[0]
        feedback.append({"participant": slot, **{condition: rankings.index(condition) + 1 for condition in CONDITIONS}})
        ratings = session.get("block_ratings", {})
        assert len(ratings) == 4
        assert {rating["condition"] for rating in ratings.values()} == set(CONDITIONS)
        for condition in CONDITIONS:
            selected = [trial for trial in trials if trial["participant"] == slot and trial["condition"] == condition]
            rating = next(rating for rating in ratings.values() if rating["condition"] == condition)
            assert rating["schema"] == "adapted-four-items-0-10-v1"
            assert rating["ease_scale"] == [1, 5] and 1 <= rating["ease"] <= 5
            assert all(0 <= rating["ratings"][key] <= 10 for key in ["mental", "physical", "temporal", "performance"])
            eligible = sum(trial["heading_eligible"] for trial in selected)
            targets = sum(trial["target_count"] for trial in selected)
            cell = {
                "participant": slot, "condition": condition, "block": selected[0]["block"],
                "formal_scenes": len(selected), "task_protocol": selected[0]["task_protocol"],
                "target_count": targets, "placed_count": sum(trial["placed_count"] for trial in selected),
                "eligible_heading_count": eligible,
            }
            for key in ["relation_accuracy", "position_axis_accuracy", "position_mae_placed",
                        "elapsed_seconds", "heading_error_placed_degrees", "adjustments_per_target",
                        "relation_accuracy_with_alignment", "position_mae_penalized",
                        "position_object_exact", "heading_error_penalized", "mae_x", "mae_y", "mae_z",
                        "adjustments", "undo", "reset"]:
                cell[key] = average([trial[key] for trial in selected])
            cell.update(
                heading_accuracy_45=sum(trial["heading_correct_45"] for trial in selected) / eligible if eligible else None,
                heading_accuracy_exact=sum(trial["heading_exact"] for trial in selected) / eligible if eligible else None,
                heading_coverage=sum(trial["heading_answered"] for trial in selected) / eligible if eligible else None,
                placement_coverage=cell["placed_count"] / targets,
                timeout_rate=sum(trial["timed_out"] for trial in selected) / 4,
                geometric_mean_seconds=math.exp(average([math.log(trial["elapsed_seconds"]) for trial in selected])),
                ease=rating["ease"], preference_rank=rankings.index(condition) + 1,
                **rating["ratings"],
                position_mae_valid_scenes=sum(trial["position_mae_placed"] is not None for trial in selected),
                heading_mae_valid_scenes=sum(trial["heading_error_placed_degrees"] is not None for trial in selected),
            )
            cells.append(cell)
    assert len(scene_condition) == 64 and set(scene_condition.values()) == {4}
    assert len(block_condition) == 16 and set(block_condition.values()) == {4}
    assert len(adjacencies) == 12 and set(adjacencies.values()) == {4}
    audit = {
        "participants": len(sessions), "formal_trials": len(trials), "practice_trials_excluded": 64,
        "condition_questionnaires": len(cells), "preference_rankings": len(feedback),
        "trials_per_condition": dict(Counter(row["condition"] for row in trials)),
        "protocol_counts": dict(all_protocols), "material_revisions": dict(Counter(row["material_revision"] for row in trials)),
        "participant_protocols": {
            s["study_slot"]: sorted({protocol_for(t) for t in s["records"] if t["stage"] == "formal"})
            for s in sessions},
        "participant_target_counts": {
            s["study_slot"]: sorted({len(task_targets(t, t["reference_snapshot"])) for t in s["records"] if t["stage"] == "formal"})
            for s in sessions},
        "uniform_task_protocol": len(all_protocols) == 1,
        "provided_reference_trials": sum(row["provided_reference_count"] for row in trials),
        "client_interface_markers": dict(Counter(row["ui_client_marker"] or "not-recorded" for row in trials)),
        "formal_time_range_utc": {
            "first_started": min(t["started_at"] for s in sessions for t in s["records"] if t["stage"] == "formal"),
            "last_ended": max(t["ended_at"] for s in sessions for t in s["records"] if t["stage"] == "formal")},
        "target_count_distribution": dict(Counter(str(row["target_count"]) for row in trials)),
        "elapsed_limit_seconds": sorted({t["time_limit_seconds"] for s in sessions for t in s["records"] if t["stage"] == "formal"}),

        "scene_condition_counts": {":".join(key): value for key, value in sorted(scene_condition.items())},
        "condition_block_participants": {str(key): value for key, value in sorted(block_condition.items())},
        "ordered_adjacent_condition_pairs": dict(sorted(adjacencies.items())),
        "diagnostic_trials": issues,
        "timeouts_by_condition": {condition: sum(row["timed_out"] for row in trials if row["condition"] == condition) for condition in CONDITIONS},
        "placement_by_condition": {
            condition: {"placed": sum(row["placed_count"] for row in trials if row["condition"] == condition),
                        "required": sum(row["target_count"] for row in trials if row["condition"] == condition)}
            for condition in CONDITIONS},
        "omitted_trials": 0, "duplicate_current_trials_omitted": 16,
        "snapshot_reference_hashes_validated": len(trials),
    }
    return trials, cells, feedback, audit


SIGN_CACHE = {}


def signed_rank_exact(differences):
    differences = np.round(np.asarray(differences, dtype=float), 12)
    differences = differences[differences != 0]
    n = len(differences)
    if not n:
        return {"statistic": 0., "p_raw": 1., "rank_biserial": 0., "nonzero_pairs": 0}
    ranks = stats.rankdata(np.abs(differences), method="average")
    observed = float(np.dot(np.sign(differences), ranks))
    if n not in SIGN_CACHE:
        bits = (np.arange(2 ** n, dtype=np.uint32)[:, None] >> np.arange(n, dtype=np.uint32)) & 1
        SIGN_CACHE[n] = bits.astype(np.int8) * 2 - 1
    distribution = SIGN_CACHE[n] @ ranks
    pvalue = float(np.mean(np.abs(distribution) >= abs(observed) - 1e-9))
    total = float(ranks.sum())
    return {"statistic": (total - abs(observed)) / 2, "p_raw": pvalue,
            "rank_biserial": observed / total, "nonzero_pairs": n}


def friedman_permutation(matrix, resamples, seed):
    # Equal rational scores can differ by machine epsilon after scene averaging.
    # Round only the inference input; exported observations keep full precision.
    matrix = np.round(matrix, 12)
    n, k = matrix.shape
    ranks = stats.rankdata(matrix, axis=1, method="average")
    ties = sum(sum(count ** 3 - count for count in np.unique(row, return_counts=True)[1])
               for row in matrix)
    correction = 1 - ties / (n * (k ** 3 - k))
    if correction == 0:
        return {"friedman_Q": 0., "df": k - 1, "p_permutation": 1., "p_chi_square": 1., "kendall_W": 0., "exceedances": resamples}
    coefficient = 12 / (n * k * (k + 1))
    offset = 3 * n * (k + 1)
    observed = (coefficient * np.square(ranks.sum(axis=0)).sum() - offset) / correction
    scipy_result = stats.friedmanchisquare(*matrix.T)
    assert abs(float(scipy_result.statistic) - observed) < 1e-8
    rng = np.random.default_rng(seed)
    exceedances = 0
    for start in range(0, resamples, 5000):
        size = min(5000, resamples - start)
        permutations = rng.random((size, n, k)).argsort(axis=2)
        totals = np.take_along_axis(np.broadcast_to(ranks, (size, n, k)), permutations, axis=2).sum(axis=1)
        values = (coefficient * np.square(totals).sum(axis=1) - offset) / correction
        exceedances += int(np.count_nonzero(values >= observed - 1e-9))
    return {"friedman_Q": float(observed), "df": k - 1,
            "p_permutation": (exceedances + 1) / (resamples + 1),
            "p_chi_square": float(scipy_result.pvalue), "kendall_W": float(observed / (n * (k - 1))),
            "exceedances": exceedances}


def summarize(cells, trials, resamples, bootstrap, seed, excluded_metrics=()):
    selected_metrics = {key: spec for key, spec in METRICS.items() if key not in excluded_metrics}
    assert selected_metrics, "At least one metric must be retained."
    participants = sorted({row["participant"] for row in cells})
    lookup = {(row["participant"], row["condition"]): row for row in cells}
    rng = np.random.default_rng(seed)
    boot_indices = rng.integers(0, len(participants), size=(bootstrap, len(participants)))
    summaries, omnibus, pairwise = [], [], []
    matrices = {}
    # Keep the original metric-to-seed mapping when excluding a measure.
    for i, (metric, spec) in enumerate(METRICS.items()):
        if metric not in selected_metrics:
            continue
        matrix = np.array([[lookup[(participant, condition)][metric] for condition in CONDITIONS] for participant in participants], dtype=float)
        assert matrix.shape == (16, 4) and np.isfinite(matrix).all()
        matrices[metric] = matrix
        stats_row = friedman_permutation(matrix, resamples, seed + i * 1009)
        omnibus.append({"metric": metric, "family": spec[4], "n_participants": 16, **stats_row})
        for j, condition in enumerate(CONDITIONS):
            values = matrix[:, j]
            ci = np.quantile(values[boot_indices].mean(axis=1), [.025, .975])
            summaries.append({"metric": metric, "name_zh": spec[0], "condition": condition, "n": len(values),
                "mean": float(values.mean()), "sd": float(values.std(ddof=1)), "median": float(np.median(values)),
                "q1": float(np.quantile(values, .25)), "q3": float(np.quantile(values, .75)),
                "mean_ci_low": float(ci[0]), "mean_ci_high": float(ci[1]), "unit": spec[2],
                "direction": spec[1], "display_multiplier": spec[3]})
        for a, b in itertools.combinations(range(4), 2):
            differences = matrix[:, a] - matrix[:, b]
            ci = np.quantile(differences[boot_indices].mean(axis=1), [.025, .975])
            pairwise.append({"metric": metric, "a": CONDITIONS[a], "b": CONDITIONS[b],
                "n": 16, "mean_difference_a_minus_b": float(differences.mean()),
                "difference_ci_low": float(ci[0]), "difference_ci_high": float(ci[1]),
                "median_difference": float(np.median(differences)),
                "positive_pairs": int(np.count_nonzero(differences > 1e-12)),
                "negative_pairs": int(np.count_nonzero(differences < -1e-12)),
                "zero_pairs": int(np.count_nonzero(np.abs(differences) <= 1e-12)),
                **signed_rank_exact(differences)})
        print("Computed", metric, flush=True)
    omnibus_key = f"p_holm_all_{len(omnibus)}_omnibus"
    pairwise_key = f"p_holm_all_{len(pairwise)}_pairs"
    for row, adjusted in zip(omnibus, holm([row["p_permutation"] for row in omnibus])):
        row[omnibus_key] = float(adjusted)
    for row, adjusted in zip(pairwise, holm([row["p_raw"] for row in pairwise])):
        row[pairwise_key] = float(adjusted)
    for metric in selected_metrics:
        selected = [row for row in pairwise if row["metric"] == metric]
        for row, adjusted in zip(selected, holm([row["p_raw"] for row in selected])):
            row["p_holm_within_6_pairs"] = float(adjusted)
    extras = []
    for metric in SUPPLEMENT:
        for condition in CONDITIONS:
            values = [lookup[(participant, condition)][metric] for participant in participants]
            extras.append({"metric": metric, "condition": condition, "mean": average(values),
                           "sd": float(np.std(values, ddof=1)), "n": len(values)})
    preference = []
    for j, condition in enumerate(CONDITIONS):
        ranks = matrices["preference_rank"][:, j]
        preference.append({"condition": condition, "mean_rank": float(ranks.mean()),
            "first": int(sum(ranks == 1)), "second": int(sum(ranks == 2)),
            "third": int(sum(ranks == 3)), "fourth": int(sum(ranks == 4)),
            "top_two": int(sum(ranks <= 2))})
    return summaries, omnibus, pairwise, extras, preference, matrices


def figures(out, summaries, matrices):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42, "ps.fonttype": 42})
    colors = ["#688eb1", "#bd9675", "#4f8c79", "#927bab"]
    lookup = {(row["metric"], row["condition"]): row for row in summaries}
    chosen = [
        ("relation_accuracy", "Spatial relation accuracy (%)"),
        ("position_axis_accuracy", "Position-code accuracy (%)"),
        ("position_mae_placed", "Position error (code levels)"),
        ("elapsed_seconds", "Timed task duration (s)"),
        ("mental", "Mental demand (0–10)"),
        ("ease", "Ease of understanding (1–5)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12.2, 7.0), constrained_layout=True)
    for ax, (metric, title) in zip(axes.flat, chosen):
        mult = METRICS[metric][3]
        matrix = matrices[metric] * mult
        for values in matrix:
            ax.plot(range(4), values, color="#c5cbd0", linewidth=.6, alpha=.5, zorder=1)
        for j, condition in enumerate(CONDITIONS):
            row = lookup[(metric, condition)]
            mean, low, high = (row[key] * mult for key in ["mean", "mean_ci_low", "mean_ci_high"])
            ax.scatter(np.full(16, j), matrix[:, j], s=14, color=colors[j], alpha=.5, zorder=2)
            ax.errorbar(j, mean, yerr=[[max(0, mean-low)], [max(0, high-mean)]], fmt="o",
                        color=colors[j], markeredgecolor="white", markersize=8, capsize=4, linewidth=2, zorder=3)
        ax.set_xticks(range(4), list(CONDITIONS))
        ax.set_title(title, loc="left", fontsize=11)
        if METRICS[metric][3] == 100:
            ax.set_ylim(-2, 105)
        elif metric == "elapsed_seconds":
            ax.set_ylim(0, 305)
        elif metric == "mental":
            ax.set_ylim(-.3, 10.5)
        elif metric == "ease":
            ax.set_ylim(.8, 5.2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.17)
        ax.set_axisbelow(True)
    fig.suptitle("HCI study · all 16 participants\nDots: participant-condition means · large dots: means with 95% participant-bootstrap CIs", fontsize=12)
    fig.savefig(out/"hci-main-results.pdf")
    fig.savefig(out/"hci-main-results.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6.5, 3.6), constrained_layout=True)
    bottom = np.zeros(4)
    rank_colors = ["#4f8c79", "#87a69b", "#c7cfce", "#e0e4e5"]
    for rank in range(1, 5):
        values = np.array([sum(matrices["preference_rank"][:, j] == rank) for j in range(4)])
        ax.bar(list(CONDITIONS), values, bottom=bottom, label="Rank "+str(rank), color=rank_colors[rank-1], edgecolor="white")
        for j, value in enumerate(values):
            if value:
                ax.text(j, bottom[j]+value/2, str(value), ha="center", va="center", color="white" if rank==1 else "#263c36")
        bottom += values
    ax.set_ylim(0, 16)
    ax.set_yticks([0, 4, 8, 12, 16])
    ax.set_ylabel("Participants")
    ax.set_title("Complete preference rankings (1 = most preferred)")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(.5, -.12), frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(out/"hci-preference.pdf")
    fig.savefig(out/"hci-preference.png", dpi=180)
    plt.close(fig)


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--permutations", type=int, default=200000)
    parser.add_argument("--bootstrap", type=int, default=50000)
    parser.add_argument("--seed", type=int, default=20261103)
    parser.add_argument("--include-heading-accuracy", action="store_true",
                        help="Add within-45-degree heading accuracy to the paper's 12-measure family.")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    trials, cells, feedback, audit = load_records(args.data_dir)
    excluded_metrics = [] if args.include_heading_accuracy else ["heading_accuracy_45"]
    summaries, omnibus, pairwise, extras, preference, matrices = summarize(
        cells, trials, args.permutations, args.bootstrap, args.seed, excluded_metrics)
    if excluded_metrics:
        cells = [{key: value for key, value in row.items()
                  if key not in excluded_metrics and key != "heading_accuracy_exact"} for row in cells]
        extras = [row for row in extras if not row["metric"].startswith("heading_accuracy")]

    write_csv(args.out/"trial-metrics.csv", trials)
    write_csv(args.out/"participant-condition.csv", cells)
    write_csv(args.out/"metric-summary.csv", summaries)
    write_csv(args.out/"omnibus-tests.csv", omnibus)
    write_csv(args.out/"pairwise-tests.csv", pairwise)
    write_csv(args.out/"supplementary-metrics.csv", extras)
    write_csv(args.out/"preference-ranks.csv", feedback)
    write_csv(args.out/"preference-summary.csv", preference)
    write_json(args.out/"data-audit.json", audit)
    metadata = {"seed": args.seed, "friedman_permutations": args.permutations,
        "selected_measures": list(matrices), "excluded_measures": excluded_metrics,
        "omnibus_family_size": len(omnibus), "pairwise_family_size": len(pairwise),
        "permutation_seed_by_measure": {key: args.seed + i * 1009
            for i, key in enumerate(METRICS) if key in matrices},
        "bootstrap_resamples": args.bootstrap, "all_participants_included": 16,
        "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
        "data_dir": str(args.data_dir.resolve()),
        "computed_at_utc": datetime.now(timezone.utc).isoformat(),
        "analysis_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "input_sha256": {
            file.name: hashlib.sha256(file.read_bytes()).hexdigest()
            for file in sorted((args.data_dir / "sessions").glob("*.json"))
            if json.loads(file.read_text(encoding="utf-8")).get("mode") == "formal"
        },
        "source_sha256": {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in [ROOT/"study.py", ROOT/"task_protocol.py",
                         ROOT/"reviewed_materials.py"]},
        "method": ("Participant-level 4-scene means; Friedman within-participant label permutations; "
                   "exact two-sided signed-rank sign flips; "
                   f"Holm across {len(omnibus)} omnibus tests and {len(pairwise)} pairwise tests; "
                   "paired percentile bootstrap CIs."),
        "notes": ["No participant excluded or separately analyzed.",
                  "Each retained measure keeps its original permutation seed; removing a measure does not change other measures' Monte Carlo draws.",
                  "Task protocols and target counts were read from each current raw session; see data-audit.json.",
                  "Subjective performance uses 0=unsuccessful and 10=successful; recorded scores are not reversed.",
                  "Position/angular errors are conditional on placed targets and available scenes; missingness and worst-case-penalty diagnostics are exported.",
                  "Timeouts retained at 300 seconds; reported duration is task duration rather than uncensored time to successful completion.",
                  "Bootstrap 95% CIs are pointwise, not multiplicity-adjusted.",
                  "Inference inputs/differences are rounded to 12 decimal places to restore theoretical ties; descriptive values retain full precision."]}
    write_json(args.out/"analysis-metadata.json", metadata)
    write_json(args.out/"results.json", {"audit": audit, "summary": summaries, "omnibus": omnibus,
        "pairwise": pairwise, "supplementary": extras, "preference": preference})
    figures(args.out, summaries, matrices)
    print("Completed all-16 analysis:", args.out, flush=True)


if __name__ == "__main__":
    run()
