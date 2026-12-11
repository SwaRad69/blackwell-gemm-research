"""Offline failure-path tests for LLT control; never invoke a hardware command."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import legion_power as lp


class PowerTests(unittest.TestCase):
    def test_full_query_uses_gpu_section_and_requires_both_values(self):
        text = ("    GPU Power Readings\n        Current Power Limit       : 55.00 W\n"
                "        Requested Power Limit     : 55.00 W\n    Module Power Readings\n"
                "        Current Power Limit       : N/A\n        Requested Power Limit     : N/A\n")
        self.assertEqual(lp.parse_limits(text), dict(current_w=55., requested_w=55.))
        with self.assertRaises(ValueError):
            lp.parse_limits(text.replace("Requested Power Limit     : 55.00 W", "Requested Power Limit     : N/A"))

    def test_audit_catches_fan_cpu_and_extra_action_changes(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            pipelines, presets = [], {}
            for name in lp.LIMITS:
                presets[name] = dict(Name=name, FanTable={"FSS1":2}, CPULongTermPowerLimit={"Value":65},
                                     GPUConfigurableTGP={"Value":int(name[3:]),"DefaultValue":60},
                                     Overrides={}, GPUPowerBoost={"Value":0}, GPUToCPUDynamicBoost={"Value":0},
                                     EnableOverclocking=False)
                step = {"$type":"LenovoLegionToolkit.Lib.Automation.Steps.GodModePresetAutomationStep, LLT",
                        "PresetId":name}
                pipelines.append(dict(Name=name, Trigger=None, Steps=[step]))
            lp.save(root/"automation.json", dict(Pipelines=pipelines))
            god = dict(Presets=presets, ActivePresetId="GPU100")
            lp.save(root/"godmode.json", god)
            self.assertEqual(lp.audit(root)[2], "GPU100")
            for key, change in (("FanTable",{"FSS1":9}),("CPULongTermPowerLimit",{"Value":85})):
                with self.subTest(key=key):
                    old = presets["GPU50"][key]
                    presets["GPU50"][key] = change
                    lp.save(root/"godmode.json", god)
                    with self.assertRaises(ValueError):
                        lp.audit(root)
                    presets["GPU50"][key] = old
            lp.save(root/"godmode.json", god)
            pipelines[0]["Steps"].append(step)
            lp.save(root/"automation.json", dict(Pipelines=pipelines))
            with self.assertRaises(ValueError):
                lp.audit(root)

    def test_verify_enforced_limit_and_power_brake(self):
        mgr = object.__new__(lp.PowerManager)
        mgr.sensors = Mock()
        for sample in (dict(reasons=0,limit_mw=65000),dict(reasons=0x80,limit_mw=55000)):
            mgr.sensors.read.return_value = sample
            with self.assertRaises(RuntimeError):
                mgr.sample(55)

    def test_interruption_restores_both_settings_and_verifies_limits(self):
        original = dict(uuid="gpu", contract="hash", mode="performance", preset="GPU100",
                        limits=dict(current_w=115, requested_w=115))
        mgr = object.__new__(lp.PowerManager)
        mgr.uuid, mgr.digest, mgr.llt = "gpu", "hash", "llt"
        mgr.snapshot = Mock(return_value=original)
        mgr.stable = Mock()
        state = dict(mode="performance", name="GPU100")
        mgr.mode, mgr.selected = lambda:state["mode"], lambda:state["name"]
        def action(*args):
            if args[1] == "quickAction":
                state.update(mode="godmode", name=args[-1])
            elif args[1:4] == ("feature","set","power-mode"):
                state["mode"] = args[-1]
            else:
                self.fail(args)
        with tempfile.TemporaryDirectory() as d, patch.object(lp,"STATE",Path(d)), \
                patch.object(lp,"command",side_effect=action), patch("fused_gemm.power",return_value=dict(ac=1)):
            mgr.journal = Path(d)/"restore.json"
            with self.assertRaises(KeyboardInterrupt):
                with mgr.session():
                    self.assertEqual(lp.read(mgr.journal), original)
                    state.update(mode="godmode",name="GPU60")
                    raise KeyboardInterrupt
            self.assertEqual(state, dict(mode="performance", name="GPU100"))
            mgr.stable.assert_called_once_with(original["limits"], restoring=True)
            self.assertFalse(mgr.journal.exists())

    def test_unplug_and_failed_restore_keep_recovery_journal(self):
        mgr = object.__new__(lp.PowerManager)
        mgr.uuid, mgr.digest, mgr.llt = "gpu", "hash", "llt"
        original = dict(uuid="gpu",contract="hash",mode="performance",preset="GPU100",
                        limits=dict(current_w=115,requested_w=115))
        with tempfile.TemporaryDirectory() as d, patch.object(lp,"command") as invoke:
            mgr.journal = Path(d)/"recover.json"
            lp.save(mgr.journal, original)
            with patch("fused_gemm.power",return_value=dict(ac=0)), self.assertRaises(RuntimeError):
                mgr.recover()
            invoke.assert_not_called()
            self.assertEqual(lp.read(mgr.journal),original)
            mgr.mode, mgr.selected = Mock(return_value="performance"), Mock(return_value="GPU100")
            mgr.stable = Mock(side_effect=RuntimeError("power limit mismatch"))
            with patch("fused_gemm.power",return_value=dict(ac=1)), self.assertRaises(RuntimeError):
                mgr.recover()
            self.assertEqual(lp.read(mgr.journal),original)


if __name__ == "__main__":
    unittest.main()
