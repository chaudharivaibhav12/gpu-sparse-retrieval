"""Validate every ranked row and summarize the one-batch timings."""

import csv
import itertools
import math
import statistics
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def oracle_rows(path, query_ids, k):
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file, delimiter="\t")
        fields = set(reader.fieldnames or ())
        qfield = "query_id" if "query_id" in fields else "qid"
        dfield = "original_id" if "original_id" in fields else "doc_id"
        require({qfield, dfield, "rank", "score"} <= fields, f"Unexpected oracle header: {fields}")
        grouped = {qid: [] for qid in query_ids}
        for row in reader:
            group = grouped[row[qfield]]
            rank, doc, score = (int(row[name]) for name in ("rank", dfield, "score"))
            require(rank == len(group) + 1, f"Oracle rank discontinuity: {row}")
            group.append((rank, doc, score))
    require(all(len(group) == k for group in grouped.values()), "Incomplete oracle")
    return grouped


def validate_top(path, oracle, warmups, rounds):
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file, delimiter="\t")
        for phase, count in (("warmup", warmups), ("measured", rounds)):
            for round_number in range(count):
                for qid, winners in oracle.items():
                    for rank, doc, score in winners:
                        row = next(reader, None)
                        require(row is not None, f"Short top-k file: {path}")
                        observed = (row["phase"], int(row["round"]), row["query_id"],
                                    int(row["rank"]), int(row["original_id"]), int(row["score"]))
                        require(observed == (phase, round_number, qid, rank, doc, score),
                                f"Top-k mismatch: {observed} for {phase}/{round_number}/{qid}/{rank}")
        require(next(reader, None) is None, f"Extra top-k rows: {path}")


def validate_timings(path, query_ids, config):
    batches, completions, device_deltas = [], [], []
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for phase, count in (("warmup", config["warmup_rounds"]), ("measured", config["repeats"])):
            for round_number in range(count):
                timing_rows = []
                for slot, qid in enumerate(query_ids):
                    row = next(reader, None)
                    require(row is not None, f"Short timing file: {path}")
                    expected = dict(phase=phase, round=round_number, slot=slot, query_id=qid,
                                    batch_index=0, batch=config["batch_size"], active=len(query_ids),
                                    docs=config["docs"], k=config["k"], mode="streams",
                                    range_size=config["range_size"], ranges=config["ranges"],
                                    score_threads=config["score_threads"],
                                    shared_device_bytes=config["shared_device_bytes"],
                                    slot_device_bytes=config["slot_device_bytes"])
                    require(all(row[key] == str(value) for key, value in expected.items()),
                            f"Timing row settings mismatch: {phase}/{round_number}/{qid} in {path}")
                    for key in ("ordered_id_mismatches", "result_score_mismatches", "schedule_mismatches"):
                        if key in row:
                            checked = config["verify_scores"] and not (
                                config["mode"] == "cuda-range-v3-batch" and config["verify_scores"] == 2
                            )
                            require(row[key] == ("0" if checked else "not_checked"),
                                    f"Unexpected correctness field {key} for {qid}")
                    duration, launch, complete, span = (
                        float(row[key]) for key in ("batch_wall_ms", "launch_offset_ms",
                                                    "completion_ms", "gpu_span_ms")
                    )
                    require(all(map(math.isfinite, (duration, launch, complete, span))) and
                            0 <= launch <= complete <= duration and span >= 0 and duration > 0,
                            f"Invalid timings for {qid} in {path}")
                    timing_rows.append((duration, complete))
                    device_deltas.append(int(row["device_used_delta_bytes"]))
                duration = timing_rows[0][0]
                require(all(row[0] == duration for row in timing_rows), "Inconsistent batch wall time")
                if phase == "measured":
                    batches.append(duration)
                    completions.extend(row[1] for row in timing_rows)
        require(next(reader, None) is None, f"Extra timing rows: {path}")
    return dict(batch_wall_ms=batches, completion_ms=completions,
                device_allocation_delta_bytes=max(device_deltas))


def quantile(values, p):
    ordered = sorted(values)
    index = p * (len(ordered) - 1)
    low, high = math.floor(index), math.ceil(index)
    return ordered[low] + (ordered[high] - ordered[low]) * (index - low)


def summarize(pairs, batch):
    arms = {}
    for arm in ("A", "B"):
        batches = [ms for pair in pairs for ms in pair[arm]["batch_wall_ms"]]
        completions = [ms for pair in pairs for ms in pair[arm]["completion_ms"]]
        arms[arm] = dict(median_batch_ms=statistics.median(batches),
                         p95_batch_ms=quantile(batches, 0.95),
                         throughput_qps=1000 * batch * len(batches) / sum(batches),
                         median_completion_ms=statistics.median(completions),
                         p95_completion_ms=quantile(completions, 0.95),
                         p99_completion_ms=quantile(completions, 0.99),
                         sampled_peak_mib=max(pair[arm]["sampled_peak_mib"] for pair in pairs),
                         device_allocation_delta_bytes=max(
                             pair[arm]["device_allocation_delta_bytes"] for pair in pairs))
    ratios = [statistics.median(pair["A"]["batch_wall_ms"]) /
              statistics.median(pair["B"]["batch_wall_ms"]) for pair in pairs]
    # Resample the independent process pairs, keeping all rounds of a process together.
    draws = [statistics.geometric_mean(draw)
             for draw in itertools.product(ratios, repeat=len(ratios))]
    return dict(arms=arms, paired_b_over_a_speedup=statistics.geometric_mean(ratios),
                speedup_by_pair=ratios, descriptive_pair_bootstrap_95=[quantile(draws, 0.025),
                                                                       quantile(draws, 0.975)])
