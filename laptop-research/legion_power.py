"""Verified LLT transactions for the five Phase 6 custom presets (Windows)."""
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path


LIMITS = {f"GPU{n}": n + 5 for n in (50, 60, 80, 90, 100)}
ROOT = Path(__file__).resolve().parent
STATE = ROOT / "raw" / "llt-controller"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, allow_nan=False, separators=(",", ":"))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def command(*args):
    return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT, timeout=12).strip()


def audit(directory):
    god = read(directory / "godmode.json")
    pipelines = read(directory / "automation.json")["Pipelines"]
    shared = None
    ids = {}
    for name in LIMITS:
        actions = [p for p in pipelines if p.get("Name") == name]
        if len(actions) != 1 or actions[0]["Trigger"] is not None or len(actions[0]["Steps"]) != 1:
            raise ValueError(f"{name} must identify one manual, single-step action")
        step = actions[0]["Steps"][0]
        if step["$type"].split(",")[0] != "LenovoLegionToolkit.Lib.Automation.Steps.GodModePresetAutomationStep":
            raise ValueError(f"Unexpected LLT step in {name}")
        ids[name] = step["PresetId"]
        preset = dict(god["Presets"][step["PresetId"]])
        tgp = dict(preset["GPUConfigurableTGP"])
        if preset.pop("Name") != name or tgp.pop("Value") != int(name[3:]):
            raise ValueError(f"Preset identity/TGP mismatch for {name}")
        preset["GPUConfigurableTGP"] = tgp
        if (any(preset[k]["Value"] != 0 for k in ("GPUToCPUDynamicBoost", "GPUPowerBoost"))
                or preset["EnableOverclocking"] or preset["Overrides"]):
            raise ValueError(f"Unexpected boost, overclock or overrides in {name}")
        if shared is not None and preset != shared:
            keys = [k for k in shared.keys() | preset.keys() if shared.get(k) != preset.get(k)]
            raise ValueError(f"Non-TGP settings differ for {name}: {keys}")
        shared = preset
    contract = dict(ids=ids, common_settings=shared, reported_w=LIMITS)
    digest = hashlib.sha256(json.dumps(contract, sort_keys=True).encode()).hexdigest()
    return contract, digest, god["ActivePresetId"]


def parse_limits(output):
    # Module Power Readings repeats these same labels with N/A on this laptop.
    section = re.search(r"(?m)^    GPU Power Readings[^\n]*\n((?:        [^\n]*(?:\n|$))+)", output)
    if not section:
        raise ValueError("Missing GPU Power Readings section")
    result = {}
    for field in ("Current", "Requested"):
        values = re.findall(rf"(?m)^\s*{field} Power Limit\s*:\s*(\d+(?:\.\d+)?) W\s*$", section[1])
        if len(values) != 1:
            raise ValueError(f"Missing or ambiguous {field} Power Limit")
        result[field.lower() + "_w"] = float(values[0])
    return result


@contextmanager
def exclusive(path):
    import msvcrt
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as f:
        f.seek(0)
        msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


class PowerManager:
    def __init__(self, uuid, sensors):
        self.uuid, self.sensors = uuid, sensors
        self.directory = Path(os.environ["LOCALAPPDATA"]) / "LenovoLegionToolkit"
        self.llt = shutil.which("llt") or str(Path(os.environ["ProgramFiles"]) / "LenovoLegionToolkit/llt.exe")
        self.contract, self.digest, _ = audit(self.directory)
        self.journal = STATE / "restore.json"

    def mode(self):
        value = command(self.llt, "feature", "get", "power-mode").lower()
        if value not in {"quiet", "balance", "performance", "extreme", "godmode"}:
            raise RuntimeError(f"Unknown active mode {value!r}")
        return value

    def selected(self):
        _, digest, ident = audit(self.directory)
        if digest != self.digest:
            raise RuntimeError("LLT preset contract changed")
        return next(name for name, key in self.contract["ids"].items() if key == ident)

    def limits(self):
        return parse_limits(command("nvidia-smi", "-i", self.uuid, "-q", "-d", "POWER"))

    def sample(self, watts=None):
        row = self.sensors.read()  # Checks AC, saver, 80 C and thermal flags.
        if row["reasons"] & 0x80:
            raise RuntimeError(f"Hardware power brake: {row}")
        if watts is not None and row["limit_mw"] != watts * 1000:
            raise RuntimeError(f"Enforced power limit changed: {row}")
        return row

    def stable(self, expected, *, restoring=False):
        deadline = time.monotonic() + 18
        consecutive, history = 0, []
        while time.monotonic() < deadline:
            if not restoring:
                self.sample()
            row = self.limits()
            history.append(dict(time_ns=time.time_ns(), **row))
            consecutive = consecutive + 1 if row == expected else 0
            if consecutive == 3:
                return history
            time.sleep(.45)
        raise RuntimeError(f"Power limits did not settle at {expected}: {history[-3:]}")

    def snapshot(self):
        mode, preset = self.mode(), self.selected()
        limits = self.limits()
        self.stable(limits)
        if mode == "godmode" and set(limits.values()) != {LIMITS[preset]}:
            raise RuntimeError("Active custom preset and full power query disagree")
        return dict(uuid=self.uuid, contract=self.digest, mode=mode, preset=preset, limits=limits)

    def switch(self, name):
        self.sample()
        self.selected()
        command(self.llt, "quickAction", name)
        if self.mode() != "godmode":
            command(self.llt, "feature", "set", "power-mode", "godmode")
        w = LIMITS[name]
        history = self.stable(dict(current_w=w, requested_w=w))
        if self.mode() != "godmode" or self.selected() != name:
            raise RuntimeError(f"LLT did not activate {name}")
        self.sample(w)
        return history

    def recover(self):
        if not self.journal.exists():
            return
        from fused_gemm import power
        original = read(self.journal)
        if original["uuid"] != self.uuid or original["contract"] != self.digest:
            raise RuntimeError("Recovery journal hardware/preset mismatch")
        if power()["ac"] != 1:
            raise RuntimeError("Restoration pending until AC is available")
        mode, name = original["mode"], original["preset"]
        if self.selected() != name or (mode == "godmode" and self.limits() != original["limits"]):
            command(self.llt, "quickAction", name)
        if self.mode() != mode:
            command(self.llt, "feature", "set", "power-mode", mode)
        self.stable(original["limits"], restoring=True)
        if (self.mode(), self.selected()) != (mode, name):
            raise RuntimeError("Original LLT state failed verification")
        self.journal.unlink()

    @contextmanager
    def session(self):
        with exclusive(STATE / "device.lock"):
            self.recover()
            original = self.snapshot()
            save(self.journal, original)
            try:
                yield original
            finally:
                self.recover()
