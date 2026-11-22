"""load_test_split must refuse a wrong acknowledgement without reading the test split.

Run from the repository root with:  py -m pytest tests -q
"""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import modelling  # noqa: E402


class LoadTestSplitTests(unittest.TestCase):
    def test_wrong_acknowledgement_is_refused_and_logged(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "access_log.txt"
            with mock.patch.object(modelling.pd, "read_csv", side_effect=AssertionError("test split was read")):
                for wrong in ["", "yes", "final evaluation", modelling.TEST_ACKNOWLEDGEMENT.upper(),
                              modelling.TEST_ACKNOWLEDGEMENT + " "]:
                    with self.assertRaises(PermissionError):
                        modelling.load_test_split(wrong, log_path=log)
            lines = log.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 5)
            self.assertTrue(all("UTC" in line and "REFUSED" in line for line in lines))

    def test_load_split_still_refuses_test(self):
        with self.assertRaises(ValueError):
            modelling.load_split("test")


if __name__ == "__main__":
    unittest.main()
