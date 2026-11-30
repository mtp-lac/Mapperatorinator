"""Selection handoff between the Qt controller and transactional importer."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6.QtWidgets import QApplication
from desktop.training_jobs import DatasetImportJob, _DatasetImportThread

APP = QApplication.instance() or QApplication([])


class DatasetSelectionJobTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.source = self.root / "Songs"
        self.source.mkdir()
        self.map = self.source / "selected.osu"
        self.map.write_text("osu file format v14", encoding="utf-8")
        self.job = DatasetImportJob()
        self.addCleanup(self.job.shutdown)
        self.request = {"source_path": str(self.source), "dataset_path": str(self.root / "out"),
                        "source_type": "stable"}

    def test_explicit_empty_selection_rejected_before_start(self):
        for field in ("selected_paths", "selected_checksums"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "Select at least one"):
                self.job.start({**self.request, field: []})
        self.assertFalse(self.job.running)

    def test_selected_file_must_belong_to_library(self):
        other = self.root / "outside.osu"
        other.touch()
        with self.assertRaisesRegex(ValueError, "chosen source"):
            self.job.start({**self.request, "selected_paths": [str(other)]})
        self.assertFalse(self.job.running)

    def test_selected_import_cannot_write_inside_source_library(self):
        with self.assertRaisesRegex(ValueError, "outside the source library"):
            self.job.start({**self.request, "dataset_path": str(self.source / "out"),
                            "selected_paths": [str(self.map)]})
        self.assertFalse(self.job.running)

    def test_worker_forwards_selected_sources_and_independent_tag_overrides(self):
        checksum = "a" * 32
        request = {**self.request, "selected_paths": [str(self.map)],
                   "selected_checksums": [checksum], "status": "ranked", "mapper_id": -1,
                   "year": None, "metadata_overrides": {checksum: {"UserTagOverrides": []}},
                   "tags_metadata": {"tags": [{"id": 1, "name": "tech"}]}}
        worker = _DatasetImportThread(request)
        with patch("desktop.training_datasets.import_dataset", return_value="complete") as importer:
            worker.run()
        self.assertIsNone(worker.error)
        self.assertEqual(worker.result, "complete")
        args, kwargs = importer.call_args
        self.assertEqual(args[0], [str(self.map)])
        self.assertEqual(kwargs["selected_checksums"], [checksum])
        self.assertEqual(kwargs["metadata_overrides"][checksum]["UserTagOverrides"], [])
        self.assertEqual(kwargs["tags_metadata"], request["tags_metadata"])


if __name__ == "__main__":
    unittest.main()
