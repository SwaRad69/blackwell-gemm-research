"""Build archive-backed cache fixtures, synthetic traces and CPU timing inputs."""

import csv
import hashlib
import json
import statistics
import subprocess
import sys
from collections import Counter
from pathlib import Path
from time import perf_counter_ns

from phase7g_cache import CacheKey, Configuration as OldConfiguration, ConfigurationCache, CONFIG_FIELDS
from phase7h_cache import EXACT, MISS, STRICT, Configuration, ExecutionCache, ExecutionKey, ValidationEvidence


def build_fixture(shape, raw, receipt_path, tag, model_hash):
    from phase7g import read_json
    from phase7g_audit import cache_fields

    root = receipt_path.parent.parent
    contract = read_json(root / "contract.json")
    design = read_json(root / "design.json")
    old = cache_fields(shape, raw, contract, design)
    old["policy"] = "native+peer-D-top5-v1"
    d = raw["descriptor"]
    layout = d["api_order"]

    def matrix(rows, cols, ld):
        return dict(shape=[rows, cols], layout=layout, leading_dimension=ld,
                    stride_elements=[1, ld], batch_stride_elements=0)

    m, n, k = (shape[c] for c in "mnk")
    operation = dict(
        types=dict(a=d["dtype"], b=d["dtype"], c=d["output"], d=d["output"],
                   compute=d["accumulation"], scale=d["scale"]),
        matrices=dict(a=matrix(k, n, d["a_ld"]), b=matrix(k, m, d["b_ld"]),
                      c=matrix(n, m, d["cd_ld"]), d=matrix(n, m, d["cd_ld"])),
        transpose_a=d["op_a"], transpose_b=d["op_b"], batch_count=d["batch_count"], epilogue=d["epilogue"],
        scaling=dict(pointer_mode="host", alpha=d["alpha"], beta=d["beta"], tensor_scale="none"),
        c_alias_d=d["c_alias_d"], weight_rotation="two buffers, same logical weights",
        logical_strides=dict(x=d["x"]["stride_elements"],
                             weights=[w["stride_elements"] for w in d["weights"]], y=d["y"]["stride_elements"]))
    fields = {n: old[n] for n in ("dimensions", "workspace_bytes", "device", "software", "operating")}
    fields.update(operation=operation, required_alignment=[256]*5, arithmetic=STRICT,
                  selector=dict(policy="native+peer_D_top5", version=1, model_sha256=model_hash))
    actual = [buf["pointer_alignment_bytes"] for buf in (d["x"], *d["weights"], d["y"])] + [256]
    candidate = raw["candidates"][tag]
    config = dict(public_tuple=[candidate["config"][key] for key in CONFIG_FIELDS],
                  workspace_bytes=candidate["workspace"], required_alignment=actual, opaque_hex=candidate["blob"])
    rounds = sorted((s["trial"], statistics.median(s["graph_us"])/design["graph_nodes"])
                    for s in raw["samples"] if s["tag"] == tag)
    if [trial for trial, _ in rounds] != list(range(5)):
        raise ValueError("Missing archived evidence rounds")
    evidence = dict(input_sha256=raw["input_sha256"],
                    distribution="independent standard normal quantized X/W; torch CPU seed 506032; identical rotated W",
                    reference="full output vs CPU FP64 on quantized operands",
                    tolerance=raw["tolerance"], relative_l2=candidate["relative_l2"], max_abs=candidate["max_abs"],
                    graph_round_us=[value for _, value in rounds])
    return dict(shape_id=shape["shape_id"], contract=fields, old_contract=old, actual_alignment=actual,
                configuration=config, evidence=evidence, selected_tag=tag)


def fixture_objects(fixture):
    key = ExecutionKey.build(**fixture["contract"])
    cfg = Configuration.bind(key, **fixture["configuration"])
    evidence = ValidationEvidence(**{**fixture["evidence"], "graph_round_us": tuple(fixture["evidence"]["graph_round_us"])})
    old_cfg = OldConfiguration(cfg.public_tuple, cfg.workspace_bytes, cfg.opaque_hex)
    return key, cfg, evidence, old_cfg


def input_key(fixture, input_hash):
    fields = fixture["old_contract"]
    return CacheKey.build(**{**fields, "validation": {**fields["validation"], "input_sha256": input_hash}})


def synthetic_reuse(out, fixtures):
    from phase7g import write_csv

    if len(fixtures) != 23:
        raise ValueError("Synthetic trace requires the frozen BF16 cohort")
    all_cache = ExecutionCache()
    objects = [fixture_objects(f) for f in fixtures]
    for key, cfg, evidence, _ in objects:
        all_cache.put(key, cfg)
        all_cache.record(key, cfg, evidence)
    snapshot = out / "cache-example-v2.json"
    all_cache.save(snapshot)
    restored = ExecutionCache.load(snapshot)
    for f, (key, cfg, evidence, _) in zip(fixtures, objects, strict=True):
        looked_up = restored.lookup(key, f["actual_alignment"], key.workspace_bytes, evidence.input_sha256,
                                   evidence.tolerance)
        if looked_up.status != EXACT or looked_up.configuration != cfg or looked_up.evidence != evidence:
            raise ValueError("Archive-backed cache snapshot failed round trip")
    trace_rows, summaries = [], []
    traces = ("changing_inputs", "identical_inputs", "alternating_shapes", "dynamic_dimensions")
    for trace in traces:
        old, new = ConfigurationCache(), ExecutionCache()
        counts = {"G_exact_key": Counter(), "H_execution_key": Counter()}
        seen_shapes, unique_inputs = set(), set()
        for step in range(256):
            index = step % len(fixtures) if trace == "dynamic_dimensions" else step % 2 if trace == "alternating_shapes" else 0
            fixture = fixtures[index]
            key, cfg, evidence, old_cfg = objects[index]
            known = (trace in ("identical_inputs", "alternating_shapes") or step == 0
                     or trace == "dynamic_dimensions" and (step // len(fixtures)) % 4 == 0)
            input_hash = (evidence.input_sha256 if known else
                          hashlib.sha256(f"synthetic/{trace}/{step}/{fixture['shape_id']}".encode()).hexdigest())
            seen_shapes.add(fixture["shape_id"])
            unique_inputs.add((fixture["shape_id"], input_hash))
            old_key = input_key(fixture, input_hash)
            old_hit = old.get(old_key) is not None
            if not old_hit:
                old.put(old_key, old_cfg)
            lookup = new.lookup(key, fixture["actual_alignment"], key.workspace_bytes, input_hash, evidence.tolerance)
            new_hit = lookup.status != MISS
            if not new_hit:
                new.put(key, cfg)
                new.record(key, cfg, evidence)
            for name, hit, validated in (("G_exact_key", old_hit, old_hit and known),
                                         ("H_execution_key", new_hit, lookup.status == EXACT)):
                counts[name].update(structural_hits=int(hit), validated_reuses=int(validated),
                                    unverified_hits=int(hit and not validated))
                trace_rows.append(dict(trace=trace, step=step, cache=name, shape_id=fixture["shape_id"],
                                       archived_input=known, input_sha256=input_hash, structural_hit=hit,
                                       exact_validated_reuse=validated))
        for name, count in counts.items():
            summaries.append(dict(trace=trace, cache=name, accesses=256, shapes=len(seen_shapes),
                                  distinct_shape_input_keys=len(unique_inputs), **count,
                                  structural_hit_rate=count["structural_hits"]/256,
                                  validated_reuse_rate=count["validated_reuses"]/256))
    write_csv(out / "synthetic-reuse-accesses.csv", trace_rows)
    write_csv(out / "synthetic-reuse-summary.csv", summaries)


def worker(out, process):
    fixtures = json.loads((out / "cache-fixtures.json").read_text(encoding="utf-8"))
    fixture = fixtures[process * 3 % len(fixtures)]
    key, cfg, evidence, old_cfg = fixture_objects(fixture)
    old, new = ConfigurationCache(), ExecutionCache()
    hit = input_key(fixture, evidence.input_sha256)
    old.put(hit, old_cfg)
    new.put(key, cfg)
    new.record(key, cfg, evidence)
    absent = "0" * 64
    old_miss = input_key(fixture, absent)
    new_miss = ExecutionKey.build(**{**fixture["contract"], "selector": dict(policy="miss", version=1, model_sha256=None)})
    args = fixture["actual_alignment"], key.workspace_bytes
    cases = dict(
        G_key_build=lambda: input_key(fixture, evidence.input_sha256),
        G_prepared_hit=lambda: old.get(hit),
        G_prepared_miss=lambda: old.get(old_miss),
        H_key_build=lambda: ExecutionKey.build(**fixture["contract"]),
        H_prepared_exact=lambda: new.lookup(key, *args, evidence.input_sha256, evidence.tolerance),
        H_prepared_unverified=lambda: new.lookup(key, *args, absent, evidence.tolerance),
        H_prepared_miss=lambda: new.lookup(new_miss, *args, absent, evidence.tolerance))
    names = list(cases)
    if process % 2:
        names.reverse()
    output = []
    for batch in range(20):
        for name in names:
            operation = cases[name]
            start = perf_counter_ns()
            for _ in range(128):
                operation()
            elapsed = (perf_counter_ns()-start)/128/1e3
            output.append(dict(process=process, batch=batch, shape_id=fixture["shape_id"], operation=name,
                               per_call_us=elapsed))
    return output


def profile_inputs(out, verify_against):
    from phase7g import read_json, write_csv, write_json

    inputs = out / "cache-timing-inputs.json"
    if verify_against:
        previous = verify_against / inputs.name
        expected = read_json(verify_against / "run.json")["timing_inputs_sha256"]
        if hashlib.sha256(previous.read_bytes()).hexdigest() != expected:
            raise ValueError("CPU timing inputs changed")
        inputs.write_bytes(previous.read_bytes())
        return read_json(inputs)
    rows = []
    for process in range(8):
        result = subprocess.run([sys.executable, str(Path(__file__).resolve()), str(out), str(process)],
                                check=True, text=True, encoding="utf-8", capture_output=True)
        rows.extend(json.loads(result.stdout))
    write_csv(out / "cache-timing.csv", rows)
    medians, distributions = {}, []
    for name in sorted({row["operation"] for row in rows}):
        values = [row["per_call_us"] for row in rows if row["operation"] == name]
        medians[name] = statistics.median(values)
        distributions.append(dict(operation=name, processes=8, batches=len(values), median_us=medians[name],
                                  p95_us=statistics.quantiles(values, n=20, method="inclusive")[18]))
    write_csv(out / "cache-timing-summary.csv", distributions)
    write_json(inputs, medians)
    return medians


if __name__ == "__main__":
    directory, process_number = sys.argv[1:]
    print(json.dumps(worker(Path(directory), int(process_number))))
