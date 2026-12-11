"""Verify the new Phase 8B receipts and apply the frozen CPU-only analysis."""

import math
import random
from collections import Counter, defaultdict
from statistics import geometric_mean, median

from phase7h_cache import CONFIG_FIELDS, EXACT, UNVERIFIED
from phase8a import COOL_C, DISTRIBUTIONS, GRAPH_NODES, PULSES, PULSE_SECONDS, START_C
from phase8a import digest, identity, read, rng_for, select_policy, timing_terms
from phase8a_analysis import POWER, percentile, require, telemetry_ok, write_table
from phase8a_reproduce import GENERATION_STAGES, crossover
from phase8b import ARMS, BOOT_DRAWS, BOOT_SEED, COLLECTION, DISPATCH_CALLS, K, REGRESSION, REUSE, SEEDS
from phase8b import STRICT_NATIVE, SUCCESS, TARGET, approval_path, authorization_record, dispatch_schedule
from phase8b import no_stop_or_journal, preparation_order, require_in_workspace, save_once, workload_order


COMPARATORS = ("vendor", "exact_strict_subset", "strict_baseline", "union_full")


def strict(row):
    config = row["config"]
    return config["split"] <= 1 or config["reduction"] == 2


def strict_fallback(arms):
    return not any(strict(row) for row in arms["vendor"]["outcomes"] if row["status"] == "checked")


def policies(passes, measured):
    first = {r["arm"]: r for r in passes["first"]}
    rows = []
    for arm in ARMS:
        prep = first[arm]
        k = K if arm == "union_prior" else None
        prefix = prep["order"] if k is None else prep["order"][:k]
        selected = select_policy(prefix, measured)
        rows.append(dict(arm=arm, requested_k=k, prefix=prefix, selected=selected,
                         cost_us=timing_terms(prefix, measured, prep["prep_us"], vendor=arm == "vendor")))
    if strict_fallback(first):
        prep, = passes["strict_fallback"]
        order = prep["order"]
        selected = next((b for b in order if measured[b]["eligible"]), None)
        prefix = order[:order.index(selected)+1] if selected else order
        rows.append(dict(arm=STRICT_NATIVE, requested_k=None, prefix=prefix, selected=selected,
                         cost_us=timing_terms(prefix, measured, prep["prep_us"], vendor=True)))
    return rows


def finite(value, lower=0.):
    return isinstance(value, (int, float)) and math.isfinite(value) and value >= lower


def verify_preparation(row, lock):
    arm = row["arm"]
    outcomes = row["outcomes"]
    require(0 < len(row["prep_us"]) and all(finite(v) for v in row["prep_us"].values())
            and {"target_layout_us", "native_query_us"} <= row["prep_us"].keys(), "Missing preparation timings")
    require(len(outcomes) <= (1 if arm == "vendor" else 73) and len({r["tag"] for r in outcomes}) == len(outcomes),
            "Proposal coverage differs")
    for name in ("native_ranks", "peer_ranks"):
        ranks = sorted(i for r in outcomes for i in r[name])
        limit = (8 if arm.startswith("union") else 0) if name == "peer_ranks" else (1 if arm == "vendor" else 65)
        require(ranks == list(range(len(ranks))) and len(ranks) <= limit, "Saved source ranks differ")
    if arm.startswith("union"):
        require({"peer_layout_us", "peer_query_us"} <= row["prep_us"].keys(), "Missing peer generation timings")
    candidates = {}
    for r in outcomes:
        require(strict(r) == r["strict"] and ".".join(str(r["config"][f]) for f in CONFIG_FIELDS) == r["tag"],
                "Incorrect public tuple")
        if r["status"] == "checked":
            blob = bytes.fromhex(r["blob"])
            require(len(blob) == 64 and 0 <= r["workspace"] <= lock["design"]["workspace_bytes"]
                    and (r["strict"] or arm == "vendor"), "Invalid target configuration")
            candidates[identity(blob)] = r

    def priority(r):
        if arm in ("vendor", "union_full"):
            return (r["tag"],)
        leading = (lock["bf16_prior"].get(r["tag"], lock["prior_unseen"]) if arm == "union_prior"
                   else min(r["native_ranks"], default=2**31-1))
        cfg = r["config"]
        return (leading, max(1, cfg["split"]), r["workspace"], *(cfg[f] for f in CONFIG_FIELDS), r["tag"])

    require(row["order"] == sorted(candidates, key=lambda b: (priority(candidates[b]), b)), "Saved order does not replay")
    return candidates


def verify_layout(d, shape):
    expected = dict(dtype="bf16", output="bf16", accumulation="fp32", scale="fp32", alpha=1, beta=0, epilogue="default",
                    api_order="COL", op_a="T", op_b="N", c_alias_d=True, batch_count=1,
                    a_ld=shape["k"], b_ld=shape["k"], cd_ld=shape["n"])
    m, n, k = (shape[c] for c in "mnk")
    require(all(d[key] == value for key, value in expected.items()) and len(d["weights"]) == 2, "Execution layout differs")
    for buf, dims in zip([d["x"], *d["weights"], d["y"]], [[m, k], [n, k], [n, k], [m, n]], strict=True):
        a = buf["pointer_alignment_bytes"]
        require(buf["shape"] == dims and buf["stride_elements"] == [dims[1], 1] and a >= 256 and not a & (a-1),
                "Saved buffer layout differs")


def verify_measurements(measurements, candidates, seed):
    require(measurements.keys() == candidates.keys(), "Missing or unplanned physical measurements")
    for blob, r in measurements.items():
        require(all(r[k] == candidates[blob][k] for k in ("tag", "config", "strict", "workspace", "blob"))
                and finite(r["bind_us"]), "Opaque measurement identity or bind cost differs")
        checks = r["validation"]
        require(set(checks) == set(DISTRIBUTIONS) and all([c["weight_index"] for c in group] == [0, 1]
                for group in checks.values()), "Incomplete validation")
        outcomes = [c for group in checks.values() for c in group]
        require(all(finite(c["wall_us"]) and c["status"] in (
            "passed", "relative_L2", "nonfinite", "launch_rejected", "bind_check_failed") for c in outcomes)
            and r["bind_failed"] == all(c["status"] == "bind_check_failed" for c in outcomes)
            and math.isclose(r["validation_us"], sum(c["wall_us"] for c in outcomes)),
            "Validation status or wall intervals differ")
        for c in outcomes:
            if c["status"] in ("passed", "relative_L2"):
                require(finite(c["relative_l2"]) and finite(c["max_abs"]) and
                        (c["relative_l2"] <= .004) == (c["status"] == "passed"), "Incorrect numerical outcome")
        passed = all(c["status"] == "passed" for c in outcomes)
        require(r["eligible"] == passed, "Numerical eligibility differs")
        rounds, graph, wall = (r[k] for k in ("rounds", "graph_round_us", "round_wall_us"))
        require(len(rounds) == len(graph) == len(wall) == (5 if passed else 0), "Missing timing rounds")
        if passed:
            require(finite(r["capture_us"]), "Invalid capture time")
        for trial, (event, graph_us, wall_us) in enumerate(zip(rounds, graph, wall, strict=True)):
            require(event["trial"] == trial and len(event["eager_us"]) == 4 and len(event["graph_replay_us"]) == 3
                    and all(finite(v) and v > 0 for v in event["eager_us"] + event["graph_replay_us"])
                    and graph_us == median(event["graph_replay_us"])/GRAPH_NODES, "Invalid event timing")
            host = [event["eager_wall_us"], event["warm_wall_us"], *event["replay_wall_us"]]
            require(len(host) == 5 and all(finite(v) for v in host)
                    and math.isclose(wall_us, sum(host)), "Invalid timed wall intervals")
    for trial in range(5):
        order = sorted(blob for blob, r in measurements.items() if r["eligible"])
        rng_for(seed, f"round/{trial}").shuffle(order)
        require(all(measurements[b]["rounds"][trial]["position"] == i for i, b in enumerate(order)),
                "Timing order does not match the seeded order")


def verify_dispatch(case, seed):
    owners = {}
    for r in case["policy_results"]:
        blob = r["selected"]
        if blob:
            owners.setdefault(blob, r["arm"])
            prep = r["dispatch_preparation"]
            require(prep["lookup_status"] == EXACT and prep["unseen_lookup"] == UNVERIFIED
                    and all(finite(prep[f]) for f in ("key_build_us", "prepared_lookup_us")) and len(prep["key_digest"]) == 64,
                    "Prepared lookup evidence differs")
        else:
            require("dispatch_preparation" not in r, "Missing selection has dispatch evidence")
    dispatch = case["prepared_dispatch"]
    require(dispatch.keys() == owners.keys(), "Physical dispatch coverage differs")
    schedule = list(dispatch_schedule(seed, owners))
    counts = Counter(b for _, _, b, _ in schedule)
    require(all(len(r["pairs"]) == counts[b] and r["lookup_arm"] == owners[b] for b, r in dispatch.items()),
            "Unexpected dispatch pair count or key owner")
    for trial, position, blob, modes in schedule:
        pair = dispatch[blob]["pairs"][trial]
        require(pair["trial"] == trial and pair["position"] == position and pair["order"] == list(modes),
                "Dispatch interleave or direct/cache order differs")
        for mode in modes:
            row = pair[mode]
            require(row["calls"] == DISPATCH_CALLS and all(finite(row[f]) and row[f] > 0 for f in (
                "cuda_event_total_us", "synchronized_wall_total_us")), "Missing dispatch block timing")


def verify_case(case, shape, label, index, session_id, lock, sha):
    key = shape["shape_id"]
    seed = rng_for(SEEDS[label], key).getrandbits(64)
    require((case["shape_id"], case["precision"], case["index"], case["session_id"], case["lock_sha256"]) ==
            (key, "bf16", index, session_id, sha), "Checkpoint identity differs")
    verify_layout(case["descriptor"], shape)
    verify_boundary(case)
    require(all(finite(case[f]) for f in ("allocation_us", "execution_layout_us", "safety_sample_us", "workload_wall_us")),
            "Missing workload wall intervals")
    pauses = case["passive_cooling"]
    require(all(0 <= r["elapsed_s"] < lock["design"]["thermal"]["cool_seconds"]
                and r["initial_c"] >= COOL_C and r["final_c"] <= START_C for r in pauses)
            and (not any(r["temperature_c"] >= COOL_C for r in case["telemetry"]) or pauses),
            "Incomplete passive cooling evidence")
    inputs = case["inputs"]
    require(set(inputs) == set(DISTRIBUTIONS) and inputs["normal"]["input_sha256"] == case["primary_reload"]["input_sha256"]
            and all(r["input_sha256"] == lock["input_sha256"][key][name] and r["seed"] == DISTRIBUTIONS[name]
                    and r["distribution"] == name and finite(r["input_and_cpu_reference_us"]) and finite(r["upload_us"])
                    for name, r in inputs.items()), "Input is outside the frozen BF16 design")
    passes = case["preparations"]
    order = preparation_order(lock, label, key)
    require(set(passes) == {"first", "repeat", "strict_fallback"}
            and [r["arm"] for r in passes["first"]] == order and [r["arm"] for r in passes["repeat"]] == order[::-1],
            "Counterbalanced preparation differs")
    arms = {r["arm"]: r for r in passes["first"]}
    fallback = passes["strict_fallback"]
    require([r["arm"] for r in fallback] == (["native_only"] if strict_fallback(arms) else []),
            "Unexpected untuned strict comparator preparation")
    full = set(arms["union_full"]["order"])
    require(set(arms["union_prior"]["order"]) == full and (not fallback or set(fallback[0]["order"]) <= full),
            "Incompatible native + peer pools")
    measured = {}
    for r in passes["first"]:
        for b, candidate in verify_preparation(r, lock).items():
            old = measured.setdefault(b, candidate)
            require(all(old[f] == candidate[f] for f in ("tag", "workspace", "strict")), "Primary arms differ on opaque metadata")
    for r in passes["repeat"] + fallback:
        verify_preparation(r, lock)
    verify_measurements(case["measurements"], measured, seed)
    expected = policies(passes, case["measurements"])
    require([{k: v for k, v in r.items() if k != "dispatch_preparation"} for r in case["policy_results"]] == expected,
            "Selection, fixed prefix or logical tuning cost did not replay")
    verify_dispatch(case, seed)


def verify_boundary(record):
    require(record["full_before"] == record["full_after"] == POWER and record["telemetry"]
            and all(telemetry_ok(r, watts=105) for r in record["telemetry"]), "Invalid operating evidence")


def verify_session(label, verified):
    lock, sha, shapes, contract = verified
    folder = COLLECTION / label
    session = read(folder / "session.json")
    require((session["label"], session["status"], session["phase"], session["seed"], session["lock_sha256"]) ==
            (label, "complete", "restored", SEEDS[label], sha)
            and session["start_time_ns"] < session["end_time_ns"] and not session["recovery_pending"]
            and session["original"] == session["restored"], "Session lacks a verified completed restoration")
    require(session["original"] == dict(uuid=contract["software"]["uuid"], contract=contract["digest"], mode="performance",
                                       preset="GPU100", limits={"current_w": 115, "requested_w": 115}),
            "Original state differs")
    auth = approval_path(label)
    require(session["approval_sha256"] == digest(auth), "Saved authorization hash differs")
    a_sha = digest(COLLECTION / "A" / "session.json") if label == "B" else None
    require(session["session_a_sha256"] == a_sha, "Session A binding differs")
    authorization_record(label, read(auth), verified, a_sha)
    for name in ("start_temperature_samples", "preset_temperature_samples"):
        samples = session[name]
        require(len(samples) == 3 and all(telemetry_ok(t, watts=105 if name.startswith("preset") else None)
                    and t["temperature_c"] <= START_C for t in samples)
                and all(b["time_ns"]-a["time_ns"] >= 250_000_000 for a, b in zip(samples, samples[1:])),
                "Invalid cool admission samples")
    require(len(session["switched"]) >= 3 and all(all(r[k] == v for k, v in POWER.items())
                                                     for r in session["switched"][-3:]), "Missing stable transition")
    pre = session["preflight"]
    verify_boundary(pre)
    anchor = lock["preflight_anchor"]
    require(pre["shape_id"] == anchor["shape_id"] and pre["input"]["input_sha256"] == anchor["archived_input_sha256"]
            and pre["strict"] and pre["validation"]["status"] == "passed"
            and 0 <= pre["validation"]["relative_l2"] <= .004 and finite(pre["validation"]["max_abs"])
            and 0 < pre["pulse_elapsed_s"] < PULSE_SECONDS and not pre["cooling"]
            and tuple(r["calls"] for r in pre["pulses"]) == PULSES
            and all(finite(r["event_us"]) and r["event_us"] > 0 and finite(r["operation_wall_us"]) for r in pre["pulses"])
            and all(r["temperature_c"] < COOL_C for r in pre["telemetry"])
            and all(finite(v) for v in pre["native_preparation_us"].values())
            and all(finite(v) for v in session["cold_initialization_us"].values()), "Invalid bounded preflight or initialization evidence")
    environment = session["environment"]
    require(environment["scheme"] == contract["scheme"] and environment["torch"] == contract["software"]["torch"]
            and environment["gpu"] == contract["software"]["gpu"] and environment["sm_count"] == contract["sm_count"]
            and environment["readings"][0]["gpu"]["driver_version"] == contract["software"]["driver"], "Saved stack differs")
    order = workload_order(lock, label)
    require(session["workload_order"] == order and set(session["case_hashes"]) == set(shapes)
            and {p.stem for p in (folder / "cases").glob("*.json")} == set(shapes), "Checkpoint coverage differs")
    cases = {}
    for index, key in enumerate(order):
        path = folder / "cases" / (key + ".json")
        require(digest(path) == session["case_hashes"][key], f"Checkpoint hash differs: {key}")
        case = read(path)
        verify_case(case, shapes[key], label, index, session["session_id"], lock, sha)
        cases[key] = case
    return session, cases


def repeat_matches(first, warm):
    return first["order"] == warm["order"] and first["outcomes"] == warm["outcomes"]


def generation_rows(label, cases):
    for shape, case in cases.items():
        first_peer = next(r["arm"] for r in case["preparations"]["first"] if r["arm"].startswith("union"))
        first = {row["arm"]: row for row in case["preparations"]["first"]}
        for pass_name, arms in case["preparations"].items():
            for i, p in enumerate(arms, 1):
                timings = p["prep_us"]
                yield dict(session=label, shape_id=shape, workload_number=case["index"]+1, pass_name=pass_name,
                           arm=p["arm"], position=i, process_first_peer=case["index"] == 0 and pass_name == "first" and p["arm"] == first_peer,
                           proposals=len(p["outcomes"]), api_candidates=len(p["order"]),
                           same_as_first=repeat_matches(first[p["arm"]], p) if pass_name == "repeat" else None,
                           generation_us=sum(timings.get(f, 0.) for f in GENERATION_STAGES),
                           total_preparation_us=sum(timings.values()),
                           **{f: timings.get(f) for f in (*GENERATION_STAGES, "sort_us")})


def policy_rows(label, cases, legacy):
    for shape, c in sorted(cases.items()):
        measured = c["measurements"]
        found = {r["arm"]: r for r in c["policy_results"]}
        full = next(r for r in c["preparations"]["first"] if r["arm"] == "union_full")
        latencies = {b: median(r["graph_round_us"][3:]) for b, r in measured.items() if r["eligible"]}
        strict_best = min((latencies[b] for b in full["order"] if b in latencies), default=None)
        full_early = latencies.get(found["union_full"]["selected"])
        exact = found["vendor"]["selected"]
        exact_api = found["vendor"]["prefix"]
        exact_arithmetic_strict = measured[exact_api[0]]["strict"] if exact_api else None
        exact_strict = exact is not None and exact_arithmetic_strict
        setup = c["allocation_us"] + c["execution_layout_us"] + sum(
            r["input_and_cpu_reference_us"] + r["upload_us"] for r in c["inputs"].values())
        first = {r["arm"]: r for r in c["preparations"]["first"]}
        warm = {r["arm"]: r for r in c["preparations"]["repeat"]}
        for arm, choice in found.items():
            blob = choice["selected"]
            costs = choice["cost_us"]
            prepared = choice.get("dispatch_preparation", {})
            tuning = sum(costs.values()) + prepared.get("key_build_us", 0.)
            steady = (tuning - sum(first[arm]["prep_us"].values()) + sum(warm[arm]["prep_us"].values())
                      if arm in warm and repeat_matches(first[arm], warm[arm]) else None)
            wall = {mode: None for mode in ("direct", "cached")}
            paired_delta = None
            if blob:
                pairs = c["prepared_dispatch"][blob]["pairs"]
                wall = {mode: median(p[mode]["synchronized_wall_total_us"]/DISPATCH_CALLS for p in pairs) for mode in wall}
                paired_delta = median((p["cached"]["synchronized_wall_total_us"]-p["direct"]["synchronized_wall_total_us"])
                                      /DISPATCH_CALLS for p in pairs)
            lat = latencies.get(blob)
            yield dict(session=label, shape_id=shape, legacy_manifest_shape=shape in legacy, arm=arm, selected=blob,
                       tag=measured[blob]["tag"] if blob else None, exact_vendor_arithmetic_strict=exact_arithmetic_strict,
                       exact_vendor_strict=exact_strict,
                       attempted=len(choice["prefix"]), prefix=" ".join(choice["prefix"]),
                       strict_best_us=strict_best, full_early_us=full_early, retimed_us=lat,
                       regret=lat/strict_best-1 if lat is not None and strict_best else None,
                       regret_vs_full=lat/full_early-1 if lat is not None and full_early else None,
                       within5=bool(lat is not None and strict_best and lat/strict_best <= SUCCESS),
                       review=bool(lat is not None and full_early and lat/full_early > REGRESSION),
                       tuning_us=tuning, steady_tuning_us=steady, setup_us=setup,
                       bind_us=costs["bind_us"], validation_us=costs["validation_us"], capture_us=costs["capture_us"],
                       early_benchmark_us=costs["early_benchmark_us"], key_build_us=prepared.get("key_build_us"),
                       prepared_lookup_us=prepared.get("prepared_lookup_us"),
                       direct_wall_us=wall["direct"], cached_wall_us=wall["cached"], paired_dispatch_delta_us=paired_delta,
                       total_10000_us=setup+tuning+REUSE*wall["cached"] if blob else None)


def dispatch_rows(label, cases):
    for shape, case in cases.items():
        for blob, item in case["prepared_dispatch"].items():
            for p in item["pairs"]:
                yield dict(session=label, shape_id=shape, blob_sha256=blob, lookup_arm=item["lookup_arm"], pair=p["trial"]+1,
                           position=p["position"]+1, first_mode=p["order"][0], calls_each=DISPATCH_CALLS,
                           direct_wall_us=p["direct"]["synchronized_wall_total_us"],
                           cached_wall_us=p["cached"]["synchronized_wall_total_us"],
                           direct_event_us=p["direct"]["cuda_event_total_us"],
                           cached_event_us=p["cached"]["cuda_event_total_us"])


def comparisons(rows):
    groups = defaultdict(dict)
    for r in rows:
        groups[r["session"], r["shape_id"]][r["arm"]] = r
    for (label, shape), group in groups.items():
        p = group["union_prior"]
        vendor = group["vendor"]
        strict_base = vendor if vendor["exact_vendor_strict"] else group.get(STRICT_NATIVE)
        bases = dict(vendor=vendor, exact_strict_subset=vendor if vendor["exact_vendor_strict"] else None,
                     strict_baseline=strict_base, union_full=group["union_full"])
        for name, base in bases.items():
            if base is None or (name == "exact_strict_subset" and not vendor["exact_vendor_strict"]):
                continue
            observed = bool(p["selected"] and base["selected"])
            yield dict(session=label, shape_id=shape, comparator=name, comparator_arm=base["arm"],
                       observed=observed, coverage_change=int(p["within5"])-int(base["within5"]),
                       kernel_speedup=base["retimed_us"]/p["retimed_us"] if observed else None,
                       total_speedup_10000=base["total_10000_us"]/p["total_10000_us"] if observed else None,
                       tuning_delta_us=p["tuning_us"]-base["tuning_us"],
                       steady_delta_us=(p["steady_tuning_us"]-base["steady_tuning_us"]
                                        if p["steady_tuning_us"] is not None and base["steady_tuning_us"] is not None else None),
                       cached_slope_delta_us=p["cached_wall_us"]-base["cached_wall_us"] if observed else None,
                       kernel_slope_delta_us=p["retimed_us"]-base["retimed_us"] if observed else None)


def break_even_rows(pairs):
    for row in pairs:
        for basis, offset in (("first", row["tuning_delta_us"]), ("steady", row["steady_delta_us"])):
            for model in ("cached", "kernel"):
                slope = row[f"{model}_slope_delta_us"]
                available = offset is not None and slope is not None
                direction, count = crossover(offset, slope) if available else ("unavailable", None)
                yield dict(session=row["session"], shape_id=row["shape_id"], comparator=row["comparator"],
                           prep_basis=basis, model=model, tuning_delta_us=offset, per_call_delta_us=slope,
                           crossing=direction, repeats=count, cheaper_at_10000=offset+REUSE*slope < 0 if available else None)


def bootstrap(rows, pairs, draws=BOOT_DRAWS):
    ids = sorted({r["shape_id"] for r in rows})
    rng = random.Random(BOOT_SEED)
    resamples = [rng.choices(ids, k=len(ids)) for _ in range(draws)]
    cohorts = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["arm"] == "union_prior":
            for label in (r["session"], "paired"):
                cohorts[label, "prior", "within5_rate"][r["shape_id"]].append(int(r["within5"]))
    for p in pairs:
        for label in (p["session"], "paired"):
            cohorts[label, p["comparator"], "coverage_change"][p["shape_id"]].append(p["coverage_change"])
            for metric in ("kernel_speedup", "total_speedup_10000"):
                if p[metric] is not None:
                    cohorts[label, p["comparator"], metric][p["shape_id"]].append(math.log(p[metric]))
    for (label, comparator, metric), values in sorted(cohorts.items()):
        sums = {key: (sum(group), len(group)) for key, group in values.items()}
        def statistic(sample):
            total, count = 0., 0
            for key in sample:
                if key in sums:
                    value, n = sums[key]
                    total += value
                    count += n
            return (math.exp(total/count) if "speedup" in metric else total/count) if count else None
        estimate = statistic(ids)
        distribution = [v for sample in resamples if (v := statistic(sample)) is not None]
        yield dict(session=label, comparator=comparator, metric=metric, observations=sum(n for _, n in sums.values()),
                   estimate=estimate, low=percentile(distribution, .025), high=percentile(distribution, .975), draws=len(distribution))


def stats(series):
    values = [x for x in series if x is not None]
    return dict(n=len(values), median=median(values) if values else None, p95=percentile(values, .95) if values else None,
                min=min(values, default=None), max=max(values, default=None))


def summarize(sessions, rows, pairs, generation, breaks, consistency):
    by_session = {}
    for label, (session, cases) in sessions.items():
        policies_by_arm = {arm: [r for r in rows if r["session"] == label and r["arm"] == arm] for arm in (*ARMS, STRICT_NATIVE)}
        stats_by_arm = {arm: dict(workloads=len(r), selected=sum(bool(x["selected"]) for x in r),
                                  within5=sum(x["within5"] for x in r), within5_rate=sum(x["within5"] for x in r)/len(r) if r else None,
                                  regret=stats(x["regret"] for x in r),
                                  regret_vs_full=stats(x["regret_vs_full"] for x in r), tuning_us=stats(x["tuning_us"] for x in r),
                                  steady_tuning_us=stats(x["steady_tuning_us"] for x in r),
                                  prepared_lookup_us=stats(x["prepared_lookup_us"] for x in r),
                                  cached_minus_direct_us=stats(x["paired_dispatch_delta_us"] for x in r))
                        for arm, r in policies_by_arm.items()}
        contrast = {}
        for base in COMPARATORS:
            group = [r for r in pairs if r["session"] == label and r["comparator"] == base]
            observed = [r for r in group if r["observed"]]
            bins = {}
            for basis in ("first", "steady"):
                for model in ("cached", "kernel"):
                    matches = [r for r in breaks if (r["session"], r["comparator"], r["prep_basis"], r["model"]) ==
                               (label, base, basis, model)]
                    bins[f"{basis}_{model}"] = dict(status_counts=Counter(r["crossing"] for r in matches),
                        first_win=stats(r["repeats"] for r in matches if r["crossing"] == "from"),
                        cheaper_at_10000=sum(r["cheaper_at_10000"] is True for r in matches))
            contrast[base] = dict(applicable=len(group), matched=len(observed),
                                  geomean_kernel_speedup=geometric_mean(r["kernel_speedup"] for r in observed) if observed else None,
                                  geomean_total_speedup_10000=geometric_mean(r["total_speedup_10000"] for r in observed) if observed else None,
                                  break_even=bins)
        gen = defaultdict(list)
        for g in generation:
            if g["session"] == label:
                gen[g["pass_name"], g["arm"], g["position"]].append(g)
        prior = policies_by_arm["union_prior"]
        legacy_counts = {}
        for is_legacy, name in ((True, "legacy"), (False, "added")):
            group = [r for r in prior if r["legacy_manifest_shape"] == is_legacy]
            legacy_counts[name] = dict(workloads=len(group), within5=sum(r["within5"] for r in group))
        by_session[label] = dict(
            arms=stats_by_arm, contrasts=contrast,
            prior_by_manifest_coverage=legacy_counts,
            full_references=sum(r["strict_best_us"] is not None for r in prior),
            review_shapes=[r["shape_id"] for r in prior if r["review"]],
            cold_initialization_us=session["cold_initialization_us"],
            preflight_native_preparation_us=session["preflight"]["native_preparation_us"],
            workload_wall_us=sum(c["workload_wall_us"] for c in cases.values()),
            safety_sample_us=sum(c["safety_sample_us"] for c in cases.values()),
            generation=[dict(pass_name=key[0], arm=key[1], position=key[2], generation_us=stats(r["generation_us"] for r in sub),
                             peer_query_us=stats(r["peer_query_us"] for r in sub),
                             peer_spikes_over_10ms=sum((r["peer_query_us"] or 0) > 10_000 for r in sub))
                        for key, sub in sorted(gen.items())])
    refs = all(v["full_references"] == 40 for v in by_session.values())
    return dict(operationally_completed=True, strict_references_complete=refs,
                engineering_target_per_session=TARGET,
                engineering_target_met=refs and all(v["arms"]["union_prior"]["within5"] >= TARGET for v in by_session.values()),
                regressions_require_review=any(v["review_shapes"] for v in by_session.values()),
                pool_or_eligibility_changes=sum(not (r["primary_pools_same"] and r["eligible_ids_same"]) for r in consistency),
                by_session=by_session)


def session_consistency(sessions):
    a, b = (sessions[label][1] for label in SEEDS)
    for key in sorted(a):
        x, y = a[key], b[key]
        pools = lambda c: {p["arm"]: p["order"] for p in c["preparations"]["first"] + c["preparations"]["strict_fallback"]}
        eligible = lambda c: {i for i, r in c["measurements"].items() if r["eligible"]}
        selected = lambda c: {r["arm"]: r["selected"] for r in c["policy_results"]}
        yield dict(shape_id=key, primary_pools_same={p: set(o) for p, o in pools(x).items()} ==
                   {p: set(o) for p, o in pools(y).items()}, primary_order_same=pools(x) == pools(y),
                   eligible_ids_same=eligible(x) == eligible(y), selections_same=selected(x) == selected(y),
                   prior_same=selected(x)["union_prior"] == selected(y)["union_prior"])


def analyze(verified, output):
    require_in_workspace(output)
    require(not output.exists(), "Choose a new output directory")
    no_stop_or_journal()
    sessions = {label: verify_session(label, verified) for label in SEEDS}
    a, b = (sessions[label][0] for label in SEEDS)
    require(a["process_id"] != b["process_id"] and a["session_id"] != b["session_id"]
            and a["end_time_ns"] < b["start_time_ns"], "Sessions are not separate and sequential")
    lock, sha, _, _ = verified
    rows = [r for label, (_, cases) in sessions.items() for r in policy_rows(label, cases, set(lock["legacy_shape_ids"]))]
    generation = [r for label, (_, cases) in sessions.items() for r in generation_rows(label, cases)]
    pairs = list(comparisons(rows))
    breaks = list(break_even_rows(pairs))
    consistency = list(session_consistency(sessions))
    result = summarize(sessions, rows, pairs, generation, breaks, consistency)
    output.mkdir(parents=True)
    dispatch = [r for label, (_, cases) in sessions.items() for r in dispatch_rows(label, cases)]
    for name, data in (("policy-results", rows), ("candidate-generation", generation), ("comparisons", pairs),
                       ("break-even", breaks), ("paired-bootstrap", list(bootstrap(rows, pairs))),
                       ("session-consistency", consistency), ("dispatch-blocks", dispatch)):
        if name == "dispatch-blocks" and not data:
            continue
        write_table(output / f"{name}.csv", data)
    save_once(output / "acceptance.json", result)
    save_once(output / "verification.json", dict(lock_sha256=sha,
        sessions={label: dict(receipt_sha256=digest(COLLECTION / label / "session.json"), checkpoints_sha256=s["case_hashes"],
                              approval_sha256=s["approval_sha256"], session_id=s["session_id"], process_id=s["process_id"],
                              restored=s["restored"], preflight_shape=s["preflight"]["shape_id"],
                              active_samples=len(s["preflight"]["telemetry"]) + sum(len(c["telemetry"]) for c in cases.values()),
                              peak_temperature_c=max(t["temperature_c"] for c in [s["preflight"], *cases.values()] for t in c["telemetry"]),
                              cooling_pauses=sum(len(c["passive_cooling"]) for c in cases.values()))
                  for label, (s, cases) in sessions.items()},
        output_sha256={p.name: digest(p) for p in sorted(output.iterdir())}))
    print(f"Wrote verified Phase 8B results to {output}")
