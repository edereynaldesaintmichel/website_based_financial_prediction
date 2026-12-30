"""Check failure paths in the pretraining benchmark without opening the GPU."""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from results.ettin_transition import kernel_gate as gate


class Gate(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dest = Path(tmp.name)
        self.probe = self.dest / "probe"
        self.enterContext(patch.object(gate, "PROBE", self.probe))
        self.enterContext(patch.dict(gate.os.environ, SEC_REFERENCE_ATTENTION=""))

    def select(self):
        return gate.select_kernel(None, None, None, None, None, self.dest)

    @patch.object(gate, "run_probe")
    def test_opt_in_and_rejection(self, probe):
        self.assertFalse(self.select())
        probe.assert_not_called()
        self.probe.touch()
        probe.return_value = False
        self.assertFalse(self.select())
        self.assertFalse(self.select())
        self.assertEqual(probe.call_count, 1)

    @patch.object(gate.traceback, "print_exc")
    @patch.object(gate, "run_probe", side_effect=subprocess.TimeoutExpired("test", 55))
    def test_timeout_keeps_default(self, probe, error):
        self.probe.touch()
        self.assertFalse(self.select())
        probe.assert_called_once()
        error.assert_called_once()

    @patch("results.ettin_kernel130.local2048.install")
    @patch.object(gate, "run_probe", return_value=True)
    def test_approval_and_recovery(self, probe, install):
        self.probe.touch()
        self.assertTrue(self.select())
        self.assertTrue(self.select())
        self.assertEqual(install.call_count, 2)
        self.assertEqual(probe.call_count, 1)
        with (
            patch.object(gate.os, "execv") as restart,
            patch.object(gate.traceback, "print_exc"),
        ):
            gate.retry_reference(self.dest)
        restart.assert_called_once()
        self.assertFalse(
            json.loads((self.dest / "kernel_selected.json").read_text())["approved"]
        )
        self.assertFalse(self.select())


if __name__ == "__main__":
    unittest.main()
