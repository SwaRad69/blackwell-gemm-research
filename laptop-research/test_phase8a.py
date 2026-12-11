"""CPU-only Phase 8A tests. Test doubles exercise thermal and receipt branches."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from phase8a import (ARMS, AUTH_TEXT, BUDGETS, DISTRIBUTIONS, H, LEGACY_SHA, LEGACY_STOP, RAW, ROOT, SafetyAbort,
                     ThermalGate, authorize, choose_shapes, compare_research, digest, historical_positions, identity,
                     original_lock, pulse_preflight, read, rows, save, select_policy, timing_terms)
from phase8a_analysis import case_positions, verify_case
from phase8a_gpu import Runtime, idle_limits, transaction_under_device_lock


def sample(c, *, ac=1, saver=0, limit=105000, reasons=0):
    return dict(temperature_c=c, state=dict(ac=ac, saver=saver), limit_mw=limit, reasons=reasons)


class Clock:
    def __init__(self):
        self.now = 0.

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


class ThermalTests(unittest.TestCase):
    def gate(self, temps):
        tick = Clock()
        return ThermalGate(lambda _: next(temps), clock=tick, sleep=tick.sleep), tick

    def test_verified_start_stays_at_or_below_60(self):
        gate, _ = self.gate(iter(map(sample, (60, 59, 60))))
        self.assertEqual(len(gate.start_samples(105)), 3)
        gate, _ = self.gate(iter(map(sample, (60, 61, 59))))
        with self.assertRaisesRegex(SafetyAbort, "at or below 60"):
            gate.start_samples(105)

    def test_70_trigger_cools_without_submitting_until_60(self):
        gate, tick = self.gate(iter(map(sample, (70, 65, 60, 62))))
        observed = []
        gate.run(lambda: observed.append(tick()))
        self.assertEqual(observed, [.5])
        self.assertEqual(gate.cooling[0]["final_c"], 60)

    def test_hard_stop_and_operating_rejections_prevent_submission(self):
        for reading in (sample(80), sample(55, ac=0), sample(55, saver=1),
                        sample(55, limit=115000), sample(55, reasons=0x80), sample(55, reasons=0x20)):
            gate, _ = self.gate(iter([reading]))
            with self.subTest(reading=reading), self.assertRaises(SafetyAbort):
                gate.run(lambda: self.fail("unexpected submission"))

    def test_preflight_fixed_bursts_and_no_followup_after_trigger(self):
        gate, _ = self.gate(iter(map(sample, (57, 58, 58, 59, 59, 60))))
        submitted = []
        pulse_preflight(gate, lambda n: submitted.append(n) or 5.)
        self.assertEqual(submitted, [1, 4, 8])
        gate, _ = self.gate(iter(map(sample, (57, 70, 66, 60))))
        submitted.clear()
        with self.assertRaisesRegex(SafetyAbort, "70 C"):
            pulse_preflight(gate, lambda n: submitted.append(n) or 5.)
        self.assertEqual(submitted, [1])

    def test_cooldown_and_session_are_bounded(self):
        tick = Clock()
        gate = ThermalGate(lambda _: sample(71), clock=tick, sleep=tick.sleep)
        with self.assertRaisesRegex(SafetyAbort, "120 seconds"):
            gate.checked(105)
        tick = Clock()
        gate = ThermalGate(lambda _: sample(58), clock=tick, sleep=tick.sleep, seconds=1)
        with self.assertRaisesRegex(SafetyAbort, "deadline"):
            gate.run(lambda: tick.sleep(1.1))

    def test_slow_telemetry_and_late_cooling_never_admit_a_batch(self):
        tick = Clock()

        def slow(_):
            tick.sleep(1.1)
            return sample(55)

        gate = ThermalGate(slow, clock=tick, sleep=tick.sleep, seconds=1)
        with self.assertRaisesRegex(SafetyAbort, "deadline"):
            gate.run(lambda: self.fail("late sample admitted a batch"))
        tick = Clock()
        gate = ThermalGate(lambda _: sample(70 if tick() == 0 else 60), clock=tick,
                           sleep=lambda _: tick.sleep(120))
        with self.assertRaisesRegex(SafetyAbort, "120 seconds"):
            gate.run(lambda: self.fail("too-late cooling admitted a batch"))

    def test_failed_batch_drains_before_post_failure_sampling(self):
        log = []
        gate = ThermalGate(lambda _: log.append("sample") or sample(60))

        def submit():
            log.append("submit")
            raise RuntimeError("mocked launch failure")

        with self.assertRaisesRegex(RuntimeError, "mocked launch"):
            gate.run(submit, on_error=lambda: log.append("drain"))
        self.assertEqual(log, ["sample", "submit", "drain", "sample"])

    def test_idle_power_check_is_bracketed_and_query_failures_abort(self):
        log = []
        gate = ThermalGate(lambda _: log.append("sample") or sample(60))

        class Manager:
            def limits(self):
                log.append("full_read")
                return {"current_w": 105, "requested_w": 105}

            def selected(self):
                return "GPU100"

            def mode(self):
                return "godmode"

        manager = Manager()
        with patch("phase8a_gpu.command", return_value="Balanced"):
            idle_limits(manager, {"scheme": "Balanced"}, gate, lambda: log.append("drain"))
        self.assertEqual(log, ["drain", "sample", "full_read", "sample"])
        with patch.object(manager, "limits", side_effect=TimeoutError("tool timed out")):
            with self.assertRaisesRegex(SafetyAbort, "idle operating contract"):
                idle_limits(manager, {"scheme": "Balanced"}, gate, lambda: None)


class PreparationTests(unittest.TestCase):
    def test_frozen_rule_reproduces_known_unknown_shapes_and_all_regimes(self):
        ids = read(ROOT / "phase7ml-partial-results/run.json")["validation_shape_ids"]
        args = (read(RAW / "phase7b-manifest.json"), set(ids),
                rows(H / "prospective-unknowns-k5.csv"), rows(H / "restricted-selections.csv"), rows(H / "paired-regressions.csv"))
        shapes = choose_shapes(*args)
        self.assertEqual(choose_shapes(*args), shapes)
        self.assertEqual(len(shapes), 12)
        self.assertEqual({x["regime"] for x in shapes}, {"large", "intermediate", "decode"})
        self.assertEqual(sum(len(x["unresolved"]) for x in shapes), 10)
        self.assertTrue(all(s["split"] == "validation" and s["precision"] == "bf16" for s in shapes))
        self.assertEqual(digest(LEGACY_STOP), LEGACY_SHA)
        self.assertNotIn("torch", sys.modules)

    def test_operator_authorization_cannot_bypass_latch_or_pending_restore(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            lock, auth, journal = (root / n for n in ("lock.json", "approval.json", "restore.json"))
            save(lock, {"test": True})
            record = dict(phase="8A", session="A", protocol_lock_sha256=digest(lock),
                          thermal_stop_sha256=LEGACY_SHA, operator="test operator", acknowledgment=AUTH_TEXT)
            save(auth, record)
            self.assertEqual(authorize(auth, "A", lock, root, journal), digest(auth))
            with self.assertRaises(ValueError):
                authorize(auth, "B", lock, root, journal)
            save(journal, {})
            with self.assertRaisesRegex(RuntimeError, "restoration journal"):
                authorize(auth, "A", lock, root, journal)
            save(root / "safety-stop.json", {})
            with self.assertRaisesRegex(RuntimeError, "stop latch"):
                authorize(auth, "A", lock, root, journal)

    def test_restore_on_failure_under_existing_transaction_semantics(self):
        with tempfile.TemporaryDirectory() as directory:
            journal = Path(directory)/"restore.json"
            events = []

            class Manager:
                def snapshot(self):
                    return dict(mode="performance", limits={"current_w": 115, "requested_w": 115})

                def recover(self):
                    events.append(read(self.journal))
                    self.journal.unlink()

            manager, session = Manager(), {}
            manager.journal = journal
            with self.assertRaises(SafetyAbort):
                with transaction_under_device_lock(manager, session, lambda: self.assertTrue(journal.exists())):
                    raise SafetyAbort("simulated interruption")
            self.assertEqual(session["restored"], session["original"])
            self.assertEqual(events, [session["original"]])
            self.assertFalse(journal.exists())

    def test_failed_restore_keeps_pending_journal_and_omits_restored_claim(self):
        with tempfile.TemporaryDirectory() as directory:
            journal = Path(directory)/"restore.json"

            class Manager:
                def snapshot(self):
                    return {"mode": "performance"}

                def recover(self):
                    raise RuntimeError("AC unavailable")

            manager, session = Manager(), {}
            manager.journal = journal
            with self.assertRaisesRegex(RuntimeError, "AC unavailable"):
                with transaction_under_device_lock(manager, session, lambda: None):
                    raise SafetyAbort("mocked AC loss")
            self.assertEqual(read(journal), session["original"])
            self.assertNotIn("restored", session)

    def test_original_research_identity_rejects_model_prior_and_shape_edits(self):
        baseline = original_lock()
        compare_research({**baseline, "sources": {}, "amendment_sha256": "new"}, baseline)
        for key, value in (("model_sha256", "different"), ("bf16_prior", {}), ("shapes", [])):
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "research inputs"):
                compare_research({**baseline, key: value}, baseline)


class AnalysisTests(unittest.TestCase):
    def test_historical_positions_keep_all_outcomes_through_incomplete_session(self):
        shape = dict(shape_id="shape", unresolved=[dict(position=i, tag=tag)
                                                  for i, tag in enumerate(("a", "b", "c", "d", "e"), 1)])
        prep = {"union_full": {"outcomes": [
            dict(tag=tag, status="checked", blob=tag.encode().hex()) for tag in ("a", "b", "c")
        ]+[dict(tag="d", status="workspace")]}}
        a, b, c = (identity(tag.encode()) for tag in ("a", "b", "c"))
        evidence = {a: dict(eligible=True, graph_round_us=[2., 3., 4., 5., 6.]),
                    b: dict(eligible=True, graph_round_us=[2., 3., 4.]),
                    c: dict(validation={"uniform": [{"status": "relative_L2"}]})}
        found = historical_positions(shape, prep, {"union_D": [b, a, c]}, evidence)
        self.assertEqual([r["status"] for r in found], ["measured", "unresolved", "rejected", "rejected", "absent"])
        self.assertEqual((found[0]["phase7h_position"], found[0]["live_d_position"], found[0]["retimed_us"]), (1, 2, 5.5))
        with tempfile.TemporaryDirectory() as directory:
            session = dict(phase7h_positions={"shape": found}, status="interrupted", case_hashes={})
            report = case_positions(Path(directory), "A", {"shapes": [shape]}, "lock", session)
        self.assertEqual([r["status"] for r in report], [r["status"] for r in found])
        self.assertTrue(all(r["session_status"] == "interrupted" for r in report))

    def test_workload_orchestration_deduplicates_measurements_and_prices_every_arm(self):
        launches, prep = [], []
        measurements = {n: dict(tag=n, workspace=0, strict=n != "vendor") for n in ("a", "b", "c", "d", "vendor")}

        class FakeRuntime(Runtime):
            def problem(self, stack, shape, kind):
                return object()

            def allocate(self, p, shape):
                pass

            def prepare_arm(self, arm, p, peer, shape):
                prep.append((arm, peer is not None))
                ids = ["vendor"] if arm == "vendor" else ["a", "b"] if arm == "native_only" else list("abcd")
                if arm == "union_prior":
                    ids = list("dcba")
                return ids, {n: measurements[n] for n in ids}, dict(prep_us={"query_us": float(len(prep))})

            def stage_input(self, p, shape, distribution):
                return {"input_sha256": distribution}

            def bind(self, p, candidate):
                launches.append(candidate["tag"])
                return candidate["tag"]

            def validate(self, p, launch, address):
                return dict(status="relative_L2" if launch == "b" else "passed")

            def timings(self, ready, evidence, seed, on_complete):
                self_test.assertEqual(set(ready), {"a", "c", "d", "vendor"})
                for key in ready:
                    evidence[key].update(graph_round_us=[1. if key == "d" else 3.]*5, round_wall_us=[2.]*5)

            def dispatch(self, p, shape, results, evidence, ready, inputs, seed):
                return {}

        self_test = self
        tick = Clock()
        gate = ThermalGate(lambda _: sample(55), clock=tick, sleep=tick.sleep)
        fake = FakeRuntime(None, None, gate, None, None, None, None)
        with patch("phase7a.descriptor", return_value={}):
            result = fake.workload({"shape_id": "development"}, 12)
        self.assertCountEqual(launches, ["vendor", "a", "b", "c", "d"])
        self.assertCountEqual(prep, [(arm, arm.startswith("union")) for arm in ARMS])
        decisions = {(r["arm"], r["requested_k"]): r for r in result["policy_results"]}
        self.assertEqual(decisions["union_native", 3]["prefix"], list("abc"))
        self.assertEqual(decisions["union_native", 3]["selected"], "a")
        self.assertEqual(decisions["union_native", 5]["selected"], "d")
        self.assertEqual(decisions["union_native", 3]["cost_us"]["early_benchmark_us"], 12.)
        self.assertNotEqual(decisions["union_native", 3]["cost_us"]["query_us"], decisions["union_prior", 3]["cost_us"]["query_us"])

    def test_no_backfill_early_selection_and_independent_policy_costs(self):
        def candidate(tag, values, eligible=True):
            return dict(tag=tag, graph_round_us=values, eligible=eligible, bind_us=10., validation_us=20.,
                        capture_us=5., round_wall_us=[2., 3., 4., 150., 150.])

        measured = {"a": candidate("a", [10, 7, 9, 100, 100]), "b": candidate("b", [11, 10, 10, 2, 2]),
                    "rejected": candidate("c", [], False)}
        self.assertIsNone(select_policy(["rejected"], measured))
        self.assertEqual(select_policy(["a", "b", "rejected"], measured), "a")
        prefix = ["a", "b"]
        one = timing_terms(prefix, measured, {"native_query_us": 7})
        two = timing_terms(prefix, measured, {"native_query_us": 10, "peer_query_us": 7})
        self.assertEqual(one["early_benchmark_us"], 18.)
        self.assertEqual(one["validation_us"], two["validation_us"])
        self.assertNotEqual(one["native_query_us"], two["native_query_us"])
        self.assertEqual(timing_terms(["a"], measured, {}, vendor=True)["early_benchmark_us"], 0.)

    def test_case_verifier_keeps_exact_vendor_out_of_strict_arms(self):
        keys = {arm: identity(blob) for arm, blob in (("strict", b"strict"), ("vendor", b"vendor"))}
        measurements = {}
        for position, (name, key) in enumerate(keys.items()):
            data = [dict(trial=t, position=position, eager_us=[1.]*4, graph_replay_us=[16.]*3) for t in range(5)]
            check = [dict(weight_index=i, status="passed", relative_l2=.001, max_abs=.2) for i in range(2)]
            measurements[key] = dict(blob=name.encode().hex(), tag=name, config=dict(split=2, reduction=2 if name=="strict" else 1),
                                     strict=name=="strict", validation=dict.fromkeys(DISTRIBUTIONS, check), eligible=True,
                                     rounds=data, graph_round_us=[1.]*5, round_wall_us=[5.]*5, bind_us=1., validation_us=3.)
        orders = {a: [keys["vendor" if a == "vendor" else "strict"]] for a in ARMS}
        results = [dict(arm=a, requested_k=k, prefix=order, realized_candidates=1, selected=order[0],
                        cost_us=timing_terms(order, measurements, {}, vendor=a=="vendor"),
                        unseen_lookup="compatible_unverified_input")
                   for a, order in orders.items() for k in ((None,) if a in ("vendor", "union_full") else BUDGETS)]
        dispatch = {key: {mode: dict(calls=4, cuda_event_total_us=4., synchronized_wall_total_us=8.)
                          for mode in ("direct", "cached")} for key in keys.values()}
        power = {"current_w": 105, "requested_w": 105}
        case = dict(shape_id="development", precision="bf16", session_id="A", lock_sha256="lock",
                    full_before=power, full_after=power, telemetry=[sample(55)],
                    inputs={n: dict(seed=s, input_sha256=n) for n, s in DISTRIBUTIONS.items()},
                    primary_reload=dict(input_sha256="normal"), policy_results=results, api_order=orders,
                    measurements=measurements, preparation={a: dict(prep_us={}) for a in ARMS}, prepared_dispatch=dispatch)
        verify_case(case, "development", "A", "lock")
        measurements[keys["strict"]]["config"]["reduction"] = 1
        with self.assertRaisesRegex(ValueError, "Strict-reduction label"):
            verify_case(case, "development", "A", "lock")


if __name__ == "__main__":
    unittest.main()
