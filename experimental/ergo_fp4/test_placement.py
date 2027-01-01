from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from quality.quality import check_placement, record_placement


class PlacementTest(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run_dir = Path(tmp.name)
        self.out = self.run_dir / "quality"
        self.out.mkdir()
        self.layout = self.run_dir / "layout.json"
        self.layout.write_text(json.dumps({"client": "node1"}))
        self.enterContext(patch.dict(os.environ, SLURM_JOB_ID="42", CUDA_VISIBLE_DEVICES=""))
        self.enterContext(patch("socket.gethostname", return_value="node1.example.org"))

    def test_affinity_can_change_between_steps(self) -> None:
        with patch("os.sched_getaffinity", side_effect=[{5, 3}, {4}]):
            record_placement(self.run_dir, "stage")
            record_placement(self.run_dir, "run")
        for phase, cpus in (("stage", [3, 5]), ("run", [4])):
            entry = json.loads((self.out / f"placement-{phase}.json").read_text())
            self.assertEqual(entry["host"], "node1")
            self.assertEqual(entry["cpus_allowed"], cpus)
            self.assertEqual(entry["cuda_visible_devices"], "")
        with patch("socket.gethostname", return_value="audit-host"):
            check_placement(self.run_dir, "run", "42")

    def test_wrong_host(self) -> None:
        with patch("socket.gethostname", return_value="node2"), self.assertRaises(ValueError):
            record_placement(self.run_dir, "stage")

    def test_missing_and_nonempty_masks(self) -> None:
        del os.environ["CUDA_VISIBLE_DEVICES"]
        with self.assertRaises(ValueError):
            record_placement(self.run_dir, "run")
        self.assertIsNone(
            json.loads((self.out / "placement-run.json").read_text())["cuda_visible_devices"]
        )
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
        with self.assertRaises(ValueError):
            record_placement(self.run_dir, "run")

    def test_wrong_job_or_changed_layout(self) -> None:
        record_placement(self.run_dir, "stage")
        with self.assertRaises(ValueError):
            check_placement(self.run_dir, "stage", "43")
        self.layout.write_text(json.dumps({"client": "node1", "head": "node2"}))
        with self.assertRaises(ValueError):
            check_placement(self.run_dir, "stage", "42")
