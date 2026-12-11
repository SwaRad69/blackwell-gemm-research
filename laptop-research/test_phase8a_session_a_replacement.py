"""CPU-only tests for the single reviewed Session A replacement."""

import shutil
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock, patch

import phase8a_session_a_replacement as retry
from legion_power import PowerManager, read, save
from phase8a import SafetyAbort
from phase8a_gpu import transaction_under_device_lock


class ReplacementTests(unittest.TestCase):
    def setUp(self):
        self.raw = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.original = self.raw / retry.COLLECTION.name
        shutil.copytree(retry.COLLECTION, self.original)
        self.replacement = self.raw / retry.REPLACEMENT.name
        self.state = self.raw / "llt-controller"
        self.authorization = self.raw / "approval.json"
        self.enterContext(patch.multiple(retry, RAW=self.raw, COLLECTION=self.original,
                                         REPLACEMENT=self.replacement, STATE=self.state))
        self.collect = self.enterContext(patch("phase8a_gpu.collect"))

    def approve(self):
        retry.issue_authorization(self.authorization, "test operator", retry.REPLACEMENT_ACK)

    def test_snapshot_failure_never_opens_the_transaction(self):
        manager = Mock(spec=PowerManager)
        manager.journal = self.state / "restore.json"
        manager.snapshot.side_effect = RuntimeError("simulated LLT status query failure")
        session, checkpoint = {}, Mock()
        with self.assertRaisesRegex(SafetyAbort, "Unable to verify the original operating contract"):
            with transaction_under_device_lock(manager, session, checkpoint):
                self.fail("The hardware switch and preflight must remain unreachable")
        self.assertEqual(session, {})
        self.assertFalse(manager.journal.exists())
        manager.recover.assert_not_called()
        checkpoint.assert_not_called()

    def test_replacement_uses_original_lock_and_shared_locks_and_preserves_the_records(self):
        self.approve()
        receipt = self.original / "A" / "session.json"
        latch = self.original / "safety-stop.json"
        before = [path.read_bytes() for path in (receipt, latch)]
        real_exclusive = retry.exclusive
        held = []

        @contextmanager
        def track_lock(path):
            with real_exclusive(path):
                held.append(path)
                try:
                    yield
                finally:
                    held.pop()

        def fake_collect(root, label, lock, lock_sha, approval_sha):
            self.assertEqual(held, [self.raw / "phase7b.lock", self.state / "device.lock"])
            self.assertEqual((root, label, lock_sha, approval_sha),
                             (self.replacement, "A", retry.READINESS_SHA, retry.digest(self.authorization)))
            self.assertEqual(lock, read(retry.LOCK))
            save(root / label / "session.json", {"status": "interrupted"})
            save(root / "safety-stop.json", {"reason": "simulated hard thermal stop"})

        self.collect.side_effect = fake_collect
        with patch.object(retry, "exclusive", track_lock):
            retry.collect_replacement(self.authorization)
        self.assertEqual([path.read_bytes() for path in (receipt, latch)], before)
        with self.assertRaisesRegex(RuntimeError, "replacement safety stop latch"):
            retry.collect_replacement(self.authorization)
        self.collect.assert_called_once()

    def test_only_the_explicit_replacement_authorization_is_accepted(self):
        with self.assertRaisesRegex(ValueError, "explicit replacement acknowledgment"):
            retry.issue_authorization(self.authorization, "test operator", retry.AUTH_TEXT)
        with self.assertRaisesRegex(ValueError, "named operator"):
            retry.issue_authorization(self.authorization, "<operator>", retry.REPLACEMENT_ACK)
        self.assertFalse(self.authorization.exists())
        self.approve()
        with self.assertRaises(FileExistsError):
            self.approve()
        record = read(self.authorization)
        for bad in ({k: v for k, v in record.items() if k != "replacement"},
                    {**record, "replacement": {**record["replacement"], "startup_latch_sha256": "different"}},
                    {**record, "replacement": {**record["replacement"], "runner_sha256": "different"}},
                    {**record, "thermal_stop_sha256": "different"}):
            with self.subTest(record=bad):
                save(self.authorization, bad)
                with self.assertRaisesRegex(ValueError, "Authorization does not match"):
                    retry.collect_replacement(self.authorization)
        self.collect.assert_not_called()

    def test_changed_or_additional_original_evidence_blocks_the_replacement(self):
        self.approve()
        for relative in ("A/session.json", "safety-stop.json", "A/cases/partial.json", "B/session.json"):
            with self.subTest(path=relative):
                path = self.original / relative
                existing = path.read_bytes() if path.exists() else None
                save(path, {"changed": True})
                with self.assertRaisesRegex(RuntimeError, "Original Session A evidence differs"):
                    retry.collect_replacement(self.authorization)
                if existing is None:
                    path.unlink()
                    path.parent.rmdir()
                else:
                    path.write_bytes(existing)
        self.collect.assert_not_called()

    def test_any_pending_journal_or_replacement_attempt_blocks_collection(self):
        self.approve()
        for name in ("restore.json", "restore.json.tmp"):
            with self.subTest(name=name):
                path = self.state / name
                save(path, {"pending": True})
                with self.assertRaisesRegex(RuntimeError, "shared restoration journal"):
                    retry.collect_replacement(self.authorization)
                self.assertEqual(read(path), {"pending": True})
                path.unlink()
        self.replacement.mkdir()
        with self.assertRaisesRegex(RuntimeError, "collection directory already exists"):
            retry.collect_replacement(self.authorization)
        self.collect.assert_not_called()


if __name__ == "__main__":
    unittest.main()
