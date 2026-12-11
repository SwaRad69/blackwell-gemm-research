import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import phase8b as b
import phase8b_analysis as analysis
import phase8b_gpu as backend
from phase7h_cache import CONFIG_FIELDS, EXACT, UNVERIFIED
from phase8a import DISTRIBUTIONS, GRAPH_NODES, SafetyAbort, identity, rng_for


def candidate(number, *, relaxed=False):
    cfg = dict.fromkeys(CONFIG_FIELDS, 0)
    cfg.update(id=number, split=2 if relaxed else 1, reduction=4 if relaxed else 0)
    opaque = bytes([number]) * 64
    return identity(opaque), dict(blob=opaque.hex(), tag=".".join(str(cfg[f]) for f in CONFIG_FIELDS),
                                  config=cfg, strict=not relaxed, status="checked", workspace=0,
                                  native_ranks=[number-1], peer_ranks=[])


def fixture():
    native = dict(candidate(i) for i in range(1, 7))
    vendor_id, vendor = candidate(42, relaxed=True)
    vendor["native_ranks"] = [0]
    key = "synthetic"
    opt = [*native]
    arms = {
        "vendor": dict(arm="vendor", order=[vendor_id], outcomes=[vendor],
                       prep_us=dict(target_layout_us=1, native_query_us=3)),
        **{arm: dict(arm=arm, order=opt, outcomes=list(native.values()),
                     prep_us=dict(target_layout_us=2, native_query_us=4, peer_layout_us=1, peer_query_us=5))
           for arm in ("union_prior", "union_full")},
    }
    fallback = dict(arm="native_only", order=opt, outcomes=list(native.values()),
                    prep_us=dict(target_layout_us=2, native_query_us=4))
    passes = dict(first=list(arms.values()), repeat=list(reversed(arms.values())), strict_fallback=[fallback])
    shape = dict(shape_id=key, m=4, n=8, k=16)
    distributions = {name: dict(seed=seed, distribution=name, input_sha256=name, input_and_cpu_reference_us=1, upload_us=1)
                     for name, seed in DISTRIBUTIONS.items()}
    lock = dict(design=dict(workspace_bytes=8*1024**2, thermal=dict(cool_seconds=120)), prior_unseen=0, bf16_prior={},
                preparation_A={key: list(arms)}, input_sha256={key: {n: n for n in distributions}})
    measured = {k: dict(c) for k, c in {**native, vendor_id: vendor}.items()}
    for j, (blob, row) in enumerate(measured.items()):
        passed = j != 0
        row.update(eligible=passed, bind_failed=False, bind_us=2, validation_us=6, capture_us=1,
                   validation={d: [dict(weight_index=i, status="passed" if passed else "relative_L2", wall_us=1,
                                        relative_l2=.001 if passed else .01, max_abs=.01) for i in (0, 1)] for d in DISTRIBUTIONS},
                   rounds=[], graph_round_us=[], round_wall_us=[])
        if passed:
            early = 10-j
            late = 14-j if j != 4 else 15
            row["graph_round_us"] = [early]*3 + [late]*2
            row["round_wall_us"] = [5]*5
    seed = rng_for(b.SEEDS["A"], key).getrandbits(64)
    for trial in range(5):
        order = sorted(blob for blob, row in measured.items() if row["eligible"])
        rng_for(seed, f"round/{trial}").shuffle(order)
        for position, blob in enumerate(order):
            us = measured[blob]["graph_round_us"][trial]
            measured[blob]["rounds"].append(dict(trial=trial, position=position, eager_us=[2]*4,
                graph_replay_us=[us*GRAPH_NODES]*3, eager_wall_us=1, warm_wall_us=1, replay_wall_us=[1]*3))
    choices = analysis.policies(passes, measured)
    owners = {}
    for row in choices:
        blob = row["selected"]
        if blob:
            owners.setdefault(blob, row["arm"])
            row["dispatch_preparation"] = dict(key_build_us=2, prepared_lookup_us=1, key_digest="a"*64,
                                               lookup_status=EXACT, unseen_lookup=UNVERIFIED)
    dispatch = {blob: dict(lookup_arm=arm, pairs=[]) for blob, arm in owners.items()}
    for trial, position, blob, modes in b.dispatch_schedule(seed, owners):
        dispatch[blob]["pairs"].append(dict(trial=trial, position=position, order=list(modes),
            direct=dict(calls=8, cuda_event_total_us=24, synchronized_wall_total_us=32),
            cached=dict(calls=8, cuda_event_total_us=28, synchronized_wall_total_us=40)))
    def buffer(dims):
        return dict(shape=dims, stride_elements=[dims[1], 1], pointer_alignment_bytes=256)
    descriptor = dict(x=buffer([4, 16]), weights=[buffer([8, 16])]*2, y=buffer([4, 8]),
        dtype="bf16", output="bf16", accumulation="fp32", scale="fp32", alpha=1, beta=0, epilogue="default",
        api_order="COL", op_a="T", op_b="N", c_alias_d=True, batch_count=1, a_ld=16, b_ld=16, cd_ld=8)
    case = dict(shape_id=key, precision="bf16", index=0, session_id="A", lock_sha256="sha", descriptor=descriptor,
                full_before=analysis.POWER, full_after=analysis.POWER,
                telemetry=[dict(temperature_c=45, state=dict(ac=1, saver=0), reasons=0, limit_mw=105000)],
                passive_cooling=[], layout_us=1, execution_layout_us=1, allocation_us=1,
                safety_sample_us=1, workload_wall_us=20, inputs=distributions, primary_reload=distributions["normal"],
                preparations=passes, measurements=measured, policy_results=choices, prepared_dispatch=dispatch)
    return shape, lock, case, opt


class DesignTests(unittest.TestCase):
    def test_manifest_and_counterbalance(self):
        lock, sha, shapes, _ = b.verify()
        self.assertEqual(len(shapes), 40)
        self.assertEqual(len(lock["legacy_shape_ids"]), 12)
        self.assertEqual(len(sha), 64)
        self.assertTrue(all(s["split"] == "test" for s in shapes.values()))
        self.assertEqual(lock["design"]["target_per_session"], 32)
        for label in b.SEEDS:
            orders = [b.preparation_order(lock, label, key) for key in shapes]
            self.assertEqual(sorted(Counter(map(tuple, orders)).values()), [6, 6, 7, 7, 7, 7])
            for i in range(3):
                self.assertEqual(sorted(Counter(o[i] for o in orders).values()), [13, 13, 14])
        self.assertTrue(all(b.preparation_order(lock, "A", key) == b.preparation_order(lock, "B", key)[::-1] for key in shapes))
        self.assertNotEqual(b.workload_order(lock, "A"), b.workload_order(lock, "B"))

    def test_verify_stays_on_metadata(self):
        open_file = Path.open
        protected = b.FINAL.resolve()
        pilot = (b.RAW / "phase7a-pilot").resolve()

        def guarded(path, *args, **kwargs):
            p = path.resolve()
            if p.is_relative_to(protected):
                self.assertIn(p.name, {"manifest.json", "design.json"})
                self.assertEqual(p.parent, protected)
            if p.is_relative_to(pilot):
                self.assertNotIn("cases", p.parts)
            self.assertFalse(p.is_relative_to(b.COLLECTION))
            return open_file(path, *args, **kwargs)

        with patch.object(Path, "open", guarded):
            b.verify()
        self.assertNotIn("torch", sys.modules)

    def test_b_authorization_binds_verified_a_and_rejects_replay(self):
        verified = b.verify()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            collection = root / "protected"
            a = collection / "A"
            a.mkdir(parents=True)
            (a / "session.json").write_text("synthetic A", encoding="utf-8")
            dest = root / "auth.json"
            with patch.object(b, "COLLECTION", collection), patch.object(b, "STATE", root), \
                 patch.object(b, "approval_path", return_value=dest), patch.object(analysis, "verify_session") as check:
                with self.assertRaises(ValueError):
                    b.approve("B", "Test operator", "wrong acknowledgment", verified)
                self.assertFalse(dest.exists())
                b.approve("B", "Test operator", b.AUTH_TEXT, verified)
                check.assert_called_once_with("A", verified)
                record = b.read(dest)
                self.assertEqual(record["session_a_sha256"], b.digest(a / "session.json"))
                b.authorization_record("B", record, verified, record["session_a_sha256"])
                with self.assertRaisesRegex(ValueError, "authorization differs"):
                    b.authorization_record("B", record, verified, "changed A")
                with self.assertRaises(FileExistsError):
                    b.approve("B", "Test operator", b.AUTH_TEXT, verified)
                (collection / "B").mkdir()
                with self.assertRaisesRegex(ValueError, "already attempted"):
                    b.admission("B", verified)
                (root / "restore.json.tmp").touch()
                with self.assertRaisesRegex(ValueError, "restoration journal"):
                    b.admission("B", verified)


class PolicyTests(unittest.TestCase):
    def test_frozen_prefix_and_strict_fallback_use_separate_rules(self):
        shape, lock, case, order = fixture()
        analysis.verify_case(case, shape, "A", 0, "A", lock, "sha")
        rows = {r["arm"]: r for r in case["policy_results"]}
        self.assertEqual(rows["union_prior"]["prefix"], order[:5])
        self.assertEqual(rows["union_prior"]["selected"], order[4])
        self.assertEqual(rows["union_full"]["selected"], order[5])
        fallback = rows[b.STRICT_NATIVE]
        self.assertEqual(fallback["selected"], order[1])
        self.assertEqual(fallback["prefix"], order[:2])
        self.assertEqual(fallback["cost_us"]["validation_us"], 12)
        self.assertEqual(fallback["cost_us"]["early_benchmark_us"], 0)
        output = {r["arm"]: r for r in analysis.policy_rows("A", {shape["shape_id"]: case}, set())}
        self.assertFalse(output["union_prior"]["within5"])
        self.assertEqual(output["union_prior"]["strict_best_us"], 9)
        self.assertEqual(output["union_prior"]["paired_dispatch_delta_us"], 1)
        self.assertEqual(output["union_prior"]["cached_wall_us"], 5)
        self.assertEqual(next(r for r in analysis.comparisons(list(output.values())) if r["comparator"] == "strict_baseline")
                         ["comparator_arm"], b.STRICT_NATIVE)

    def test_verify_rejects_changed_hash_schedule_or_timing(self):
        shape, lock, case, _ = fixture()
        case["inputs"]["uniform"]["input_sha256"] = "drift"
        with self.assertRaisesRegex(ValueError, "frozen BF16"):
            analysis.verify_case(case, shape, "A", 0, "A", lock, "sha")
        case["inputs"]["uniform"]["input_sha256"] = "uniform"
        first_blob = next(iter(case["prepared_dispatch"]))
        pair = case["prepared_dispatch"][first_blob]["pairs"][0]
        pair["cached"]["calls"] = 9
        with self.assertRaisesRegex(ValueError, "dispatch block"):
            analysis.verify_case(case, shape, "A", 0, "A", lock, "sha")

    def test_session_verifier_checks_saved_preflight_restore_and_checkpoint(self):
        shape, lock, case, _ = fixture()
        key = shape["shape_id"]
        pinned_path = "raw/phase7b-final/manifest.json"
        lock.update(pinned_inputs={pinned_path: "manifest"},
                    preflight_anchor=dict(shape_id="control", archived_input_sha256="control-input"))
        contract = dict(software=dict(uuid="uuid", torch="torch", gpu="gpu", driver="driver"),
                        digest="contract", scheme="balanced", sm_count=26)
        verified = lock, "sha", {key: shape}, contract
        restored = dict(uuid="uuid", contract="contract", mode="performance", preset="GPU100",
                        limits={"current_w": 115, "requested_w": 115})
        samples = [dict(case["telemetry"][0], time_ns=i*250_000_000) for i in range(3)]
        preflight = dict(full_before=analysis.POWER, full_after=analysis.POWER, telemetry=samples, cooling=[],
                         shape_id="control", input=dict(input_sha256="control-input"), strict=True,
                         validation=dict(status="passed", relative_l2=.001, max_abs=.01), pulse_elapsed_s=.5,
                         pulses=[dict(calls=i, event_us=1, operation_wall_us=2) for i in (1, 4, 8)],
                         native_preparation_us=dict(native_query_us=2))
        session = dict(label="A", status="complete", phase="restored", seed=b.SEEDS["A"], lock_sha256="sha",
                       start_time_ns=1, end_time_ns=2, recovery_pending=False, original=restored, restored=restored,
                       session_id="A", session_a_sha256=None, start_temperature_samples=samples, preset_temperature_samples=samples,
                       switched=[analysis.POWER]*3, preflight=preflight, cold_initialization_us={"backend_import": 2},
                       environment=dict(scheme="balanced", torch="torch", gpu="gpu", sm_count=26,
                                        readings=[dict(gpu=dict(driver_version="driver"))]), workload_order=[key])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            auth = root / "approval.json"
            b.save_once(auth, dict(phase="8B", session="A", acknowledgment=b.AUTH_TEXT, lock_sha256="sha",
                archived_thermal_stop_sha256=b.LEGACY_SHA, phase8a_verification_sha256=b.PINNED["phase8a-results/verification.json"],
                final_manifest_sha256="manifest", session_a_sha256=None, operator="Test operator"))
            path = root / "A" / "cases" / (key+".json")
            b.save_once(path, case)
            session.update(approval_sha256=b.digest(auth), case_hashes={key: b.digest(path)})
            b.save_once(root / "A" / "session.json", session)
            with patch.object(analysis, "COLLECTION", root), patch.object(analysis, "approval_path", return_value=auth):
                loaded, cases = analysis.verify_session("A", verified)
                self.assertEqual(loaded["restored"], restored)
                self.assertEqual(set(cases), {key})
                path.write_text("tampered", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "Checkpoint hash differs"):
                    analysis.verify_session("A", verified)

    def test_paired_bootstrap_keeps_both_visits(self):
        rows = [dict(session=s, shape_id=k, arm="union_prior", within5=s == "A") for s in "AB" for k in ("x", "y")]
        output = {r["session"]: r for r in analysis.bootstrap(rows, [], draws=30)}
        self.assertEqual([output[l]["estimate"] for l in ("A", "B", "paired")], [1, 0, .5])
        self.assertEqual((output["paired"]["low"], output["paired"]["high"], output["paired"]["draws"]), (.5, .5, 30))

    def test_break_even_separates_cold_steady_kernel_and_wall(self):
        row = dict(session="A", shape_id="x", comparator="vendor", tuning_delta_us=10000, steady_delta_us=None,
                   cached_slope_delta_us=-1, kernel_slope_delta_us=2)
        a, b_, c, d = list(analysis.break_even_rows([row]))
        self.assertEqual((a["crossing"], a["repeats"], a["cheaper_at_10000"]), ("from", 10001, False))
        self.assertEqual(b_["crossing"], "never")
        self.assertEqual(c["crossing"], d["crossing"])
        self.assertIsNone(c["cheaper_at_10000"])

    def test_engineering_target_requires_both_sessions_and_all_references(self):
        sessions = {s: (dict(cold_initialization_us={}, preflight=dict(native_preparation_us={})), {}) for s in "AB"}
        rows = [dict(session=s, arm="union_prior", shape_id=f"s{i}", selected="blob", within5=i < 32, legacy_manifest_shape=i < 12,
                     regret=0, regret_vs_full=0, tuning_us=1, steady_tuning_us=1, prepared_lookup_us=1,
                     paired_dispatch_delta_us=0, strict_best_us=1, review=False) for s in "AB" for i in range(40)]
        self.assertTrue(analysis.summarize(sessions, rows, [], [], [], [])["engineering_target_met"])
        rows[40]["within5"] = False
        self.assertFalse(analysis.summarize(sessions, rows, [], [], [], [])["engineering_target_met"])
        rows[40]["within5"] = True
        rows[79]["strict_best_us"] = None
        self.assertFalse(analysis.summarize(sessions, rows, [], [], [], [])["engineering_target_met"])


class BackendTests(unittest.TestCase):
    def test_dispatch_uses_balanced_guarded_eight_call_blocks(self):
        class Event:
            def __init__(self, **kwargs):
                pass
            def record(self):
                pass
            def synchronize(self):
                pass
            def elapsed_time(self, end):
                return .02

        runtime = backend.FinalRuntime(SimpleNamespace(cuda=SimpleNamespace(Event=Event)), None, None, None, None, None, None)
        counts, block = Counter(), []
        launches = {key: lambda i, key=key: block.append((key, "direct")) for key in ("x", "y")}
        choices = [dict(arm=arm, selected=key) for arm, key in zip(b.ARMS, ("x", "x", "y"))]

        def guarded(fn):
            self.assertFalse(block)
            answer = fn()
            self.assertEqual(len(block), 8)
            self.assertEqual(len(set(block)), 1)
            counts[block[0]] += 1
            block.clear()
            return answer, 30.

        def prepared(p, shape, choice, candidate, launch, inputs):
            return lambda i: block.append((choice["selected"], "cached"))

        with patch.object(runtime, "gpu_batch", side_effect=guarded), patch.object(runtime, "prepared_launch", side_effect=prepared):
            measured = runtime.dispatch_blocks(None, {}, choices, {"x": {}, "y": {}}, launches, {}, 42)
        for blob, r in measured.items():
            self.assertEqual(Counter(p["order"][0] for p in r["pairs"]), {"direct": 6, "cached": 6})
            self.assertEqual(counts[blob, "direct"], 12)
            self.assertEqual(counts[blob, "cached"], 12)

    def test_safety_failure_latches_and_preserves_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            session_args = (dict(input_sha256={"x": {}}), "sha", {}, {})

            def interrupt(session, folder, verified, checkpoint):
                session["case_hashes"]["x"] = "saved"
                session["current"] = "y"
                session["incomplete_preparation"] = {"first": [{"prep_us": {"peer_query_us": 241_000}}]}
                checkpoint()
                raise SafetyAbort("80 C")

            with patch.object(backend, "COLLECTION", root), patch.object(backend, "STATE", root), \
                 patch.object(backend, "run_session", side_effect=interrupt):
                with self.assertRaises(SafetyAbort):
                    backend.collect("A", session_args, "auth", None)
            self.assertEqual(b.read(root / "safety-stop.json")["current"], "y")
            receipt = b.read(root / "A" / "session.json")
            self.assertEqual(receipt["status"], "interrupted")
            self.assertEqual(receipt["case_hashes"], {"x": "saved"})
            self.assertEqual(receipt["incomplete_preparation"]["first"][0]["prep_us"]["peer_query_us"], 241_000)


if __name__ == "__main__":
    unittest.main()
