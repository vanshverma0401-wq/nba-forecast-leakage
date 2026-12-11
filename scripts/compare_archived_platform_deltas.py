#!/usr/bin/env python3
"""Check archived native Darwin and Ubuntu predictions and summarize numerical drift."""

import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

from nba_study.inference import GAME, METRICS, probability_losses


REFERENCE_DIR = Path("artifacts/draft-v1")
PROOF_DIR = Path("artifacts/revision-checks")
TOLERANCE = 1e-6
CONTEXT = ["experiment", "protocol", "recipe", "model"]
PREDICTION_FIELDS = ["probability", "oob_accuracy"]
SCORE_FIELDS = [*METRICS, "accuracy_iid_se", *(f"{metric}_equal_season" for metric in METRICS)]
HYPOTHESIS_FIELDS = ["estimate", "lower_95", "upper_95", "lower_adjusted", "upper_adjusted"]
PREDICTIONS = ("predictions_main.csv.gz", "predictions_final.csv.gz", "predictions_extensions.csv.gz",
               "predictions_neural.csv.gz")
MISMATCHES = {"predictions_main.csv.gz", "predictions_final.csv.gz", "predictions_neural.csv.gz", "scores.csv"}


def _hash(path, *, decompress=False):
    with (gzip.open(path, "rb") if decompress else path.open("rb")) as stream:
        return sha256(stream.read()).hexdigest()


def _proof(path):
    return {"artifact": path.name, "sha256": _hash(path)}, json.loads(path.read_text())


def _bind_tables(darwin, ubuntu, darwin_dir, ubuntu_dir, ubuntu_predictions_dir):
    if (not darwin.get("verified") or ubuntu.get("verified") is not False
            or darwin["platform"].split()[0] != "Darwin" or ubuntu["platform"].split()[0] != "Linux"
            or darwin["network_attempts"] != 0 or ubuntu["network_attempts"] != 0
            or ubuntu.get("numeric_tolerance") != {"atol": TOLERANCE, "rtol": 0.0, "inclusive": True}):
        raise ValueError("Expected a passed Darwin proof and the failed native Ubuntu proof")
    compared = ubuntu["compared"]
    if ([row["path"] for row in compared] != [row["path"] for row in darwin["compared"]]
            or ubuntu["modern_source_sha256"] != darwin["modern_source_sha256"]
            or any(row["comparison"] != "identical content" for row in darwin["compared"])):
        raise ValueError("The archives did not compare the same reference tables and cached inputs")
    mismatch_paths = {r["path"] for r in compared if r["comparison"] == "mismatch"}
    if (len(compared) != 65 or ubuntu.get("failed_comparisons") != 4
            or mismatch_paths != {(REFERENCE_DIR / name).as_posix() for name in MISMATCHES}):
        raise ValueError("Expected the original 61-of-65 native Ubuntu result")

    records = {r["path"]: r for r in compared}
    bindings, frames = [], {}
    for name in (*PREDICTIONS, "scores.csv", "hypotheses.csv"):
        record = records[(REFERENCE_DIR / name).as_posix()]
        archive = ubuntu_predictions_dir if name in PREDICTIONS else ubuntu_dir
        paths = (darwin_dir / name, archive / name)
        hashes = tuple(_hash(path, decompress=name.endswith(".gz")) for path in paths)
        if hashes != (record["reference_sha256"], record["actual_sha256"]):
            raise ValueError(f"Archived SHA-256 differs from the native proof for {name}")
        if archive != ubuntu_dir and (ubuntu_dir / name).is_file():
            if _hash(ubuntu_dir / name, decompress=True) != hashes[1]:
                raise ValueError(f"The overlapping Ubuntu archives disagree for {name}")
        bindings.append({"table": name, "ubuntu_archive": archive.name,
                         "darwin_decompressed_sha256": hashes[0], "ubuntu_decompressed_sha256": hashes[1],
                         "native_comparison": record["comparison"]})
        frames[name] = tuple(pd.read_csv(path, dtype=str, keep_default_na=False, low_memory=False)
                             for path in paths)
    return bindings, frames


def _deltas(left, right, fields):
    if left.shape != right.shape or not left.columns.equals(right.columns):
        raise ValueError("Table structure or column order differs")
    exact = [name for name in left if name not in fields]
    if not left[exact].equals(right[exact]):
        raise ValueError("Row order, IDs, outcome labels, or discrete metadata differ")
    result = pd.DataFrame(index=left.index)
    for field in fields:
        if not left[field].eq("").equals(right[field].eq("")):
            raise ValueError(f"Missingness differs for {field}")
        l, r = (pd.to_numeric(frame[field].replace("", np.nan)).to_numpy(dtype=float)
                for frame in (left, right))
        present = left[field].ne("").to_numpy()
        if not np.isfinite(l[present]).all() or not np.isfinite(r[present]).all():
            raise ValueError(f"Non-finite values in {field}")
        result[field] = r - l
    return result


def _statistics(values):
    values = values.abs().dropna()
    return {"compared_values": len(values), "above_tolerance": int(values.gt(TOLERANCE).sum()),
            "max_absolute_difference": float(values.max()) if len(values) else None,
            "mean_absolute_difference": float(values.mean()) if len(values) else None}


def _groups(table, frame, deltas):
    records = []
    for key, index in frame.groupby(CONTEXT, sort=True).groups.items():
        records.append({"table": table, **dict(zip(CONTEXT, key, strict=True)), "rows": len(index),
                        "metrics": {name: _statistics(deltas.loc[index, name]) for name in deltas}})
    return records


def _check_scores(predictions, reference):
    games = pd.concat([p[[*CONTEXT, *GAME, "home_win", "probability"]] for p in predictions],
                      ignore_index=True)
    vector = probability_losses(games.home_win, games.probability)
    games[METRICS] = vector
    losses = games.groupby([*CONTEXT, *GAME], as_index=False)[METRICS].mean()
    pooled = losses.groupby(CONTEXT)[METRICS].mean()
    pooled["n_games"] = losses.groupby(CONTEXT).size()
    pooled["accuracy_iid_se"] = np.sqrt(pooled.accuracy * (1 - pooled.accuracy) / pooled.n_games)
    equal_season = losses.groupby([*CONTEXT, "season_id"])[METRICS].mean().groupby(CONTEXT).mean()
    expected = reference.set_index(CONTEXT).sort_index()[["n_games", *SCORE_FIELDS]].astype(float)
    actual = pooled.join(equal_season.add_suffix("_equal_season"))[expected.columns]
    if not actual.index.equals(expected.index) or not np.array_equal(actual.n_games, expected.n_games):
        raise ValueError("Archived score group identities or game counts disagree with native prediction rows")
    difference = float((actual - expected).abs().to_numpy().max())
    if difference > 1e-12:
        raise ValueError("Archived scores disagree with aggregation of the native per-game prediction rows")
    return difference


def compare(darwin_dir, ubuntu_dir, ubuntu_predictions_dir, darwin_proof, ubuntu_proof):
    darwin_source, darwin = _proof(darwin_proof)
    ubuntu_source, ubuntu = _proof(ubuntu_proof)
    bindings, frames = _bind_tables(darwin, ubuntu, darwin_dir, ubuntu_dir, ubuntu_predictions_dir)

    groups, differences = [], []
    for table in PREDICTIONS:
        left, right = frames[table]
        if left.duplicated([*CONTEXT, "game_id", "seed"]).any():
            raise ValueError(f"Duplicate prediction key in {table}")
        deltas = _deltas(left, right, [name for name in PREDICTION_FIELDS if name in left])
        groups.extend(_groups(table, left, deltas))
        differences.append(deltas.assign(model=left.model))

    left, right = frames["scores.csv"]
    score_deltas = _deltas(left, right, SCORE_FIELDS)
    score_records = _groups("scores.csv", left, score_deltas)
    largest = score_deltas.log_loss.abs().idxmax()
    log_loss_drift = {name: left.at[largest, name] for name in CONTEXT}
    log_loss_drift.update(darwin=float(left.at[largest, "log_loss"]), ubuntu=float(right.at[largest, "log_loss"]),
                          ubuntu_minus_darwin=float(score_deltas.at[largest, "log_loss"]),
                          n_games=int(left.at[largest, "n_games"]))
    score_reaggregation = {platform: _check_scores([frames[name][index] for name in PREDICTIONS],
                                                   frames["scores.csv"][index])
                           for index, platform in enumerate(("darwin", "ubuntu"))}

    prediction_deltas = pd.concat(differences, ignore_index=True)
    score_deltas = score_deltas.assign(model=left.model)
    summary = {}
    for model, frame in prediction_deltas.groupby("model", sort=True):
        aggregate = score_deltas.loc[score_deltas.model.eq(model)]
        summary[model] = {"forecast_rows": len(frame),
                          "probability": _statistics(frame.probability),
                          "oob_accuracy": _statistics(frame.oob_accuracy),
                          "score_log_loss": _statistics(aggregate.log_loss)}

    left, right = frames["hypotheses.csv"]
    hypothesis_deltas = _deltas(left, right, HYPOTHESIS_FIELDS)
    hypotheses = [{"hypothesis": row.hypothesis, "n_games": int(row.n_games), "decision": row.decision,
                   "max_absolute_difference": float(hypothesis_deltas.iloc[index].abs().max())}
                  for index, row in enumerate(left.itertuples())]
    return {
        "schema_version": 1,
        "absolute_tolerance": TOLERANCE,
        "source_proofs": {
            "darwin": {**darwin_source, "revision": darwin["revision"], "platform": darwin["platform"]},
            "ubuntu": {**ubuntu_source, "revision": ubuntu["revision"], "platform": ubuntu["platform"]},
            "ubuntu_native_refit_sha256": ubuntu_source["sha256"],
        },
        "native_verification": {"verified": False, "tables_agreeing": 61, "tables_compared": 65,
                                "tables_exceeding_tolerance": sorted(MISMATCHES)},
        "table_bindings": bindings,
        "structural_fields_exact_and_in_original_row_order": True,
        "forecast_count_unit": "rows, including repeated seeds and protocol aliases",
        "groups": [*groups, *score_records],
        "model_summary": summary,
        "models_with_probability_drift_above_tolerance": [
            name for name, record in summary.items() if record["probability"]["above_tolerance"]
        ],
        "largest_score_log_loss_drift": log_loss_drift,
        "score_reaggregation_max_absolute_difference": score_reaggregation,
        "hypotheses": hypotheses,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--darwin-dir", type=Path, default=REFERENCE_DIR)
    parser.add_argument("--ubuntu-dir", type=Path, required=True, help="Native Ubuntu aggregate tables")
    parser.add_argument("--ubuntu-predictions-dir", type=Path, required=True, help="Four native Ubuntu forecast tables")
    parser.add_argument("--darwin-proof", type=Path,
                        default=PROOF_DIR / "clean_execution_darwin_final_release.json")
    parser.add_argument("--ubuntu-proof", type=Path, default=PROOF_DIR / "clean_execution_ubuntu_arm64_repeat.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.darwin_dir, args.ubuntu_dir, args.ubuntu_predictions_dir,
                     args.darwin_proof, args.ubuntu_proof)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(args.output)


if __name__ == "__main__":
    main()
