"""Verify completed Phase 8A development receipts and summarize prospective results offline."""

import csv
import math
import random
from collections import defaultdict
from statistics import geometric_mean, mean, median

from phase8a import (ARMS, BUDGETS, COOL_C, D_MODEL, DISTRIBUTIONS, GRAPH_NODES, H, HARD_C, PULSES, PULSE_SECONDS,
                     SESSION_SEEDS, START_C, digest, historical_positions, identity, read, save, select_policy,
                     timing_terms)


POWER = {"current_w": 105, "requested_w": 105}
POLICY_IDS = {(arm, k) for arm in ARMS for k in ((None,) if arm in ("vendor", "union_full") else BUDGETS)}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def telemetry_ok(row, *, watts=None):
    return (row["temperature_c"] < HARD_C and row["state"]["ac"] == 1 and row["state"]["saver"] == 0
            and not (row["reasons"] & 0xe0) and (watts is None or row["limit_mw"] == watts*1000))


def verify_case(case, shape_id, session_id, lock_sha, *, shape=None):
    require((case["shape_id"], case["precision"], case["session_id"], case["lock_sha256"]) ==
            (shape_id, "bf16", session_id, lock_sha), "Unexpected case identity")
    if shape is not None:
        m, n, k = (shape[c] for c in "mnk")
        d = case["descriptor"]
        expected = dict(dtype="bf16", output="bf16", accumulation="fp32", scale="fp32", alpha=1, beta=0,
                        epilogue="default", api_order="COL", op_a="T", op_b="N", c_alias_d=True,
                        a_ld=k, b_ld=k, cd_ld=n, batch_count=1)
        require(all(d[key] == value for key, value in expected.items()) and len(d["weights"]) == 2
                and all(buf["shape"] == dims and buf["stride_elements"] == [dims[1], 1]
                        and buf["pointer_alignment_bytes"] >= 256
                        for buf, dims in zip([d["x"], *d["weights"], d["y"]], [[m,k], [n,k], [n,k], [m,n]])),
                "Execution layout differs from the archived contract")
        require(case["inputs"]["normal"]["input_sha256"] == shape["archived_input_sha256"],
                "Primary BF16 input differs from its Phase 7 archive")
        require(case["phase7h_positions"] == historical_positions(shape, case["preparation"], case["api_order"],
                                                                   case["measurements"]),
                "Historical position evidence differs")
    require(case["full_before"] == case["full_after"] == POWER and case["telemetry"]
            and all(telemetry_ok(r, watts=105) for r in case["telemetry"]), "Invalid case operating evidence")
    inputs = case["inputs"]
    require(set(inputs) == set(DISTRIBUTIONS) and all(row["seed"] == DISTRIBUTIONS[name] for name, row in inputs.items())
            and inputs["normal"]["input_sha256"] == case["primary_reload"]["input_sha256"], "Invalid input evidence")
    results = case["policy_results"]
    require({(r["arm"], r["requested_k"]) for r in results} == POLICY_IDS and len(results) == len(POLICY_IDS),
            "Unexpected policy coverage")
    measurements = case["measurements"]
    orders = case["api_order"]
    require(set(orders) == set(case["preparation"]) == set(ARMS), "Missing independent arm preparation")
    require(set(measurements) == set().union(*case["api_order"].values()), "Missing or unplanned measurements")
    full = set(orders["union_full"])
    require(all(set(orders[arm]) == full for arm in ("union_native", "union_prior", "union_D"))
            and set(orders["native_only"]) <= full and len(orders["vendor"]) <= 1, "Incompatible policy pools")
    for key, row in measurements.items():
        require(key == identity(bytes.fromhex(row["blob"])), "Opaque configuration hash differs")
        require(row["strict"] == (row["config"]["split"] <= 1 or row["config"]["reduction"] == 2),
                "Strict-reduction label differs")
        validation = row["validation"]
        require(set(validation) == set(DISTRIBUTIONS) and
                all([check["weight_index"] for check in group] == [0, 1] for group in validation.values()),
                "Incomplete full-output validation")
        passed = all(check["status"] == "passed" for group in validation.values() for check in group)
        require(row["eligible"] == passed, "Incorrect eligibility label")
        if passed:
            require(all(math.isfinite(check["relative_l2"]) and 0 <= check["relative_l2"] <= .004
                        and math.isfinite(check["max_abs"]) and check["max_abs"] >= 0
                        for group in validation.values() for check in group), "Numerical threshold exceeded")
            require([r["trial"] for r in row["rounds"]] == list(range(5)) and len(row["round_wall_us"]) == 5
                    and len(row["graph_round_us"]) == 5, "Missing candidate timing rounds")
            for r, us in zip(row["rounds"], row["graph_round_us"], strict=True):
                require(len(r["eager_us"]) == 4 and len(r["graph_replay_us"]) == 3
                        and all(math.isfinite(v) and v > 0 for v in r["eager_us"] + r["graph_replay_us"])
                        and us == median(r["graph_replay_us"])/GRAPH_NODES, "Invalid event intervals")
        else:
            require(not row["rounds"], "A rejected candidate was benchmarked")
    for trial in range(5):
        positions = sorted(row["rounds"][trial]["position"] for row in measurements.values() if row["eligible"])
        require(positions == list(range(len(positions))), "Invalid physical round coverage")
    for result in results:
        arm, k = (result[n] for n in ("arm", "requested_k"))
        order = case["api_order"][arm]
        expected = order if k is None else order[:k]
        require(result["prefix"] == expected and len(expected) == result["realized_candidates"]
                and len(set(order)) == len(order), "Invalid logical policy prefix")
        if arm != "vendor":
            require(all(measurements[k]["strict"] for k in order), "Relaxed candidate in a strict arm")
        require(select_policy(expected, measurements) == result["selected"], "Selection did not reproduce from early rounds")
        require(result["cost_us"] == timing_terms(expected, measurements, case["preparation"][arm]["prep_us"],
                                                   vendor=arm == "vendor"), "Policy costs do not reproduce")
        if result["selected"]:
            dispatched = case["prepared_dispatch"][result["selected"]]
            require(result["unseen_lookup"] == "compatible_unverified_input"
                    and all(dispatched[mode]["calls"] == 4 and dispatched[mode]["cuda_event_total_us"] > 0
                            and dispatched[mode]["synchronized_wall_total_us"] > 0 for mode in ("direct", "cached")),
                    "Missing prepared dispatch evidence")


def verified_session(folder, label, lock, lock_sha):
    session = read(folder / "session.json")
    require((session["label"], session["lock_sha256"], session["status"]) == (label, lock_sha, "complete")
            and session["seed"] == SESSION_SEEDS[label] and not session["recovery_pending"]
            and session["restored"] == session["original"] and session["end_time_ns"] > session["start_time_ns"]
            and session["loaded_model_sha256"] == lock["model_sha256"],
            f"Session {label} lacks a verified completed restoration")
    for name in ("start_temperature_samples", "preset_temperature_samples"):
        samples = session[name]
        require(len(samples) == 3 and all(telemetry_ok(t, watts=105 if name.startswith("preset") else None)
                                         and t["temperature_c"] <= START_C for t in samples),
                "Missing three cool starting samples")
    require(len(session["switched"]) >= 3 and all(
        all(t[k] == v for k, v in POWER.items()) for t in session["switched"][-3:]), "Missing stable transition")
    preflight = session["preflight"]
    anchor_input = next(s["archived_input_sha256"] for s in lock["shapes"] if s["shape_id"] == lock["anchor"])
    require(preflight["shape_id"] == lock["anchor"] and preflight["strict"] and preflight["validation"]["status"] == "passed"
            and 0 <= preflight["validation"]["relative_l2"] <= .004 and preflight["input"]["input_sha256"] == anchor_input
            and preflight["full_before"] == preflight["full_after"] == POWER
            and tuple(r["calls"] for r in preflight["pulses"]) == PULSES
            and 0 < preflight["pulse_elapsed_s"] < PULSE_SECONDS and not preflight["cooling"]
            and all(r["event_us"] > 0 for r in preflight["pulses"]) and preflight["telemetry"]
            and all(telemetry_ok(t, watts=105) and t["temperature_c"] < COOL_C for t in preflight["telemetry"]),
            "Missing bounded preflight evidence")
    case_positions(folder, label, lock, lock_sha, session)
    paths = {s["shape_id"]: folder / "cases" / (s["shape_id"] + ".json") for s in lock["shapes"]}
    require(set(paths) == session["case_hashes"].keys() and sorted(session["workload_order"]) == sorted(paths)
            and {p.stem for p in (folder/"cases").glob("*.json")} == set(paths), "Workload checkpoint coverage differs")
    cases = {}
    for shape_id, path in paths.items():
        require(digest(path) == session["case_hashes"][shape_id], "Case receipt hash mismatch")
        case = read(path)
        shape = next(s for s in lock["shapes"] if s["shape_id"] == shape_id)
        verify_case(case, shape_id, session["session_id"], lock_sha, shape=shape)
        cases[shape_id] = case
    return session, cases


def case_positions(folder, label, lock, lock_sha, session):
    wanted = {s["shape_id"]: historical_positions(s) for s in lock["shapes"] if s["unresolved"]}
    ledger = session["phase7h_positions"] if session else wanted
    require(set(ledger) == set(wanted), "Historical ledger shape coverage differs")
    output = []
    for shape, baseline in wanted.items():
        current = ledger[shape]
        require([(r["phase7h_position"], r["tag"]) for r in current] ==
                [(r["phase7h_position"], r["tag"]) for r in baseline], "Historical position coverage differs")
        if session and shape in session["case_hashes"]:
            path = folder / "cases" / (shape + ".json")
            require(digest(path) == session["case_hashes"][shape], "Historical case checkpoint hash differs")
            case = read(path)
            require(case["session_id"] == session["session_id"] and case["lock_sha256"] == lock_sha
                    and current == case["phase7h_positions"], "Historical ledger conflicts with the case")
        for row in current:
            require(row["status"] in {"measured", "rejected", "absent", "unresolved"}
                    and 0 <= row["completed_rounds"] <= 5, "Invalid historical status")
            if row["status"] == "measured":
                require(row["completed_rounds"] == 5 and row["retimed_us"] > 0 and row["blob_sha256"]
                        and row["live_d_position"] is not None, "Incomplete measured evidence in the ledger")
            output.append(dict(session=label, session_status=session.get("status", "in_progress") if session else "not_started",
                               shape_id=shape, **row))
    return output


def export_positions(root, lock, lock_sha, output):
    path = output.resolve()
    require(not any(path.is_relative_to(p) for p in (root.parent, H, D_MODEL.parent)),
            "Write position reports outside prior and raw archives")
    all_rows = []
    for label in SESSION_SEEDS:
        folder = root / label
        file = folder / "session.json"
        session = read(file) if file.exists() else None
        if session is not None:
            require((session["label"], session["lock_sha256"]) == (label, lock_sha), "Unexpected session provenance")
        all_rows.extend(case_positions(folder, label, lock, lock_sha, session))
    write_table(path, all_rows)


def effective_rows(label, cases):
    rows = []
    for shape_id, case in cases.items():
        measured = case["measurements"]
        order = case["api_order"]["union_full"]
        eligible = [measured[k] for k in order if measured[k]["eligible"]]
        best = min((median(r["graph_round_us"][3:]) for r in eligible), default=None)
        full = next(r for r in case["policy_results"] if r["arm"] == "union_full")["selected"]
        exact = next(r for r in case["policy_results"] if r["arm"] == "vendor")["selected"]
        full_us = median(measured[full]["graph_round_us"][3:]) if full else None
        vendor_us = median(measured[exact]["graph_round_us"][3:]) if exact else None
        vendor_strict = bool(exact and measured[exact]["strict"])
        setup = case["execution_layout_us"] + case["allocation_us"] + sum(
            r["input_and_cpu_reference_us"] + r["upload_us"] for r in case["inputs"].values())
        for choice in case["policy_results"]:
            key = choice["selected"]
            selected = measured[key] if key else None
            latency = median(selected["graph_round_us"][3:]) if selected else None
            regret = latency/best-1 if latency is not None and best is not None else None
            wall = case["prepared_dispatch"][key]["cached"]["synchronized_wall_total_us"]/4 if selected else None
            costs = choice["cost_us"]
            dispatch_prep = choice.get("dispatch_preparation", {})
            startup = sum(costs.values()) + dispatch_prep.get("key_build_us", 0.)
            rows.append(dict(session=label, shape_id=shape_id, arm=choice["arm"], k=choice["requested_k"],
                             realized_k=choice["realized_candidates"], selected=key,
                             tag=selected["tag"] if selected else None, retimed_us=latency,
                             best_reference_us=best, full_early_retimed_us=full_us, vendor_us=vendor_us,
                             vendor_strict=vendor_strict, regret=regret,
                             regret_vs_full_early=latency/full_us-1 if latency is not None and full_us else None,
                             within5=regret is not None and regret <= .05, tuning_us=startup,
                             independent_prep_us=sum(case["preparation"][choice["arm"]]["prep_us"].values()),
                             bind_us=costs["bind_us"], validation_us=costs["validation_us"],
                             capture_us=costs["capture_us"], early_benchmark_us=costs["early_benchmark_us"],
                             key_build_us=dispatch_prep.get("key_build_us"),
                             prepared_lookup_us=dispatch_prep.get("prepared_lookup_us"),
                             shared_setup_us=setup, dispatch_wall_us_per_call=wall,
                             total_10000_us=startup + setup + 10000*wall if selected else None))
    return rows


def percentile(values, q):
    values = sorted(values)
    p = (len(values)-1)*q
    floor, ceiling = math.floor(p), math.ceil(p)
    return values[floor] + (values[ceiling]-values[floor])*(p-floor)


def bootstrap(rows):
    by_id = {(r["session"], r["shape_id"], r["arm"], r["k"]): r for r in rows}
    shapes = sorted({r["shape_id"] for r in rows})
    rng = random.Random(805079)
    draws = [shapes] + [rng.choices(shapes, k=len(shapes)) for _ in range(10000)]
    output = []
    for k in BUDGETS:
        for comparator in ("native_only", "union_native", "union_prior", "union_full"):
            peer_k = None if comparator == "union_full" else k
            values = {}
            for shape in shapes:
                pairs = [(by_id[lab, shape, "union_D", k], by_id[lab, shape, comparator, peer_k])
                         for lab in ("A", "B")]
                rates = [int(a["within5"])-int(b["within5"]) for a, b in pairs]
                logs = [math.log(b["retimed_us"]/a["retimed_us"]) for a, b in pairs if a["retimed_us"] and b["retimed_us"]]
                values[shape] = rates, logs
            for i, metric in enumerate(("within5_rate_change", "kernel_speedup")):
                point, distribution = None, []
                for n, draw in enumerate(draws):
                    selected = [v for shape in draw for v in values[shape][i]]
                    if selected:
                        value = mean(selected)
                        value = math.exp(value) if i else value
                        if n == 0:
                            point = value
                        else:
                            distribution.append(value)
                output.append(dict(k=k, comparator=comparator, metric=metric, estimate=point,
                                   low=percentile(distribution, .025) if distribution else None,
                                   high=percentile(distribution, .975) if distribution else None,
                                   observations=sum(len(v[i]) for v in values.values()), draws=len(distribution)))
    return output


def write_table(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(root, lock, lock_sha, output):
    require(not (root / "safety-stop.json").exists(), "A Phase 8A safety stop precludes completed-session acceptance")
    a, ca = verified_session(root/"A", "A", lock, lock_sha)
    b, cb = verified_session(root/"B", "B", lock, lock_sha)
    require(a["session_id"] != b["session_id"] and a["end_time_ns"] < b["start_time_ns"],
            "Sessions were not independent and sequential")
    per_workload = effective_rows("A", ca) + effective_rows("B", cb)
    summaries, groups = [], defaultdict(list)
    for row in per_workload:
        groups[row["session"], row["arm"], row["k"]].append(row)
    for (label, arm, k), members in groups.items():
        regrets = [r["regret"] for r in members if r["regret"] is not None]
        observed = [r for r in members if r["retimed_us"] is not None and r["vendor_us"] is not None]
        strict_set = [r for r in observed if r["vendor_strict"]]
        summaries.append(dict(session=label, arm=arm, k=k, workouts=len(members), selected_n=sum(r["selected"] is not None for r in members),
                              within5_n=sum(r["within5"] for r in members), mean_regret=mean(regrets) if regrets else None,
                              median_regret=median(regrets) if regrets else None,
                              p95_regret=percentile(regrets, .95) if regrets else None, max_regret=max(regrets, default=None),
                              vendor_geomean_speedup=geometric_mean(r["vendor_us"]/r["retimed_us"] for r in observed)
                              if observed else None, strict_vendor_pairs=len(strict_set),
                              strict_vendor_geomean_speedup=geometric_mean(r["vendor_us"]/r["retimed_us"] for r in strict_set)
                              if strict_set else None))
    cross_session = []
    for shape in sorted(ca):
        aa, bb = ca[shape], cb[shape]
        cross_session.append(dict(shape_id=shape, input_hashes_same=all(aa["inputs"][n]["input_sha256"] ==
                                                                       bb["inputs"][n]["input_sha256"] for n in DISTRIBUTIONS),
                                  union_ids_same=set(aa["api_order"]["union_full"]) == set(bb["api_order"]["union_full"]),
                                  eligible_ids_same={k for k, r in aa["measurements"].items() if r["eligible"]} ==
                                  {k for k, r in bb["measurements"].items() if r["eligible"]},
                                  selections_same=[r["selected"] for r in aa["policy_results"]] ==
                                                  [r["selected"] for r in bb["policy_results"]]))
    decision = {}
    for label in ("A", "B"):
        native = sorted(groups[label, "union_native", 5], key=lambda r: r["shape_id"])
        prior = sorted(groups[label, "union_prior", 5], key=lambda r: r["shape_id"])
        d = sorted(groups[label, "union_D", 5], key=lambda r: r["shape_id"])
        qualified = {}
        for name, base in (("native", native), ("prior", prior)):
            pairs = [(x, y) for x, y in zip(d, base, strict=True) if x["selected"] and y["selected"]]
            quality = sum(r["within5"] for r in d)-sum(r["within5"] for r in base)
            ratio = geometric_mean(y["retimed_us"]/x["retimed_us"] for x, y in pairs) if pairs else None
            cost = geometric_mean(y["total_10000_us"]/x["total_10000_us"] for x, y in pairs) if pairs else None
            qualified[name] = dict(additional_within5=quality, geomean_kernel_speedup=ratio, geomean_total_speedup=cost,
                                   qualifies=len(pairs) == 12 and (quality >= 2 or ratio >= 1.03) and cost > 1)
        decision[label] = dict(native_within5=sum(r["within5"] for r in native),
                               native_regression_needs_review=any(r["regret_vs_full_early"] is not None and
                                                                   r["regret_vs_full_early"] > .20 for r in native),
                               reference_present=all(r["best_reference_us"] is not None for r in native),
                               D_comparisons=qualified)
    ready = all(r["input_hashes_same"] and r["union_ids_same"] and r["eligible_ids_same"] for r in cross_session)
    output = output.resolve()
    require(not any(output.is_relative_to(p) for p in (root.parent, H, D_MODEL.parent)),
            "Write summaries outside prior and raw archives")
    output.mkdir(parents=True)
    write_table(output/"policy-results.csv", per_workload)
    write_table(output/"metrics.csv", summaries)
    write_table(output/"session-consistency.csv", cross_session)
    write_table(output/"paired-bootstrap.csv", bootstrap(per_workload))
    export_positions(root, lock, lock_sha, output/"phase7h-positions.csv")
    save(output/"acceptance.json", dict(operationally_completed=True, stable_inputs_and_pools=ready, by_session=decision,
                                      native_threshold_met=ready and all(d["reference_present"] and d["native_within5"] >= 10
                                                                         and not d["native_regression_needs_review"]
                                                                         for d in decision.values()),
                                      prefer_D_threshold_met=ready and all(d["reference_present"] and all(
                                          row["qualifies"] for row in d["D_comparisons"].values()) for d in decision.values())))
