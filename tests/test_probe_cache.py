"""Probe cache metadata tests using mocked ffprobe only; no media."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from opendubstage.mix.transitions import ProbeCache


def result(stdout, returncode=0):
    return SimpleNamespace(returncode=returncode, stdout=stdout)


class TestProbeCache(unittest.TestCase):
    def test_non_object_or_bad_json_cache_is_reprobed(self):
        for invalid in ("[]", "null", "17", '"string"', "{broken"):
            with self.subTest(invalid=invalid), TemporaryDirectory() as tmp:
                path = Path(tmp) / "cache.json"
                path.write_text(invalid)
                with patch("opendubstage.mix.transitions.subprocess.run",
                           return_value=result("12.5\n")) as run:
                    cache = ProbeCache(path)
                    self.assertEqual(cache("fixture.wav"), 12.5)
                    self.assertEqual(cache("fixture.wav"), 12.5)
                run.assert_called_once()
                self.assertEqual(json.loads(path.read_text()), {"fixture.wav": 12.5})

    def test_cache_preserves_known_and_unknown_while_reprobing_invalid_entries(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "cache.json"
            invalid = [True, False, "3.0", -1, 0, float("nan"), float("inf"),
                       float("-inf"), [], {}, 10**400]
            cached = {f"bad-{i}": value for i, value in enumerate(invalid)}
            cached.update({"known": 8.5, "unknown": None})
            path.write_text(json.dumps(cached))
            with patch("opendubstage.mix.transitions.subprocess.run",
                       return_value=result("4.25")) as run:
                cache = ProbeCache(path)
                self.assertEqual(cache("known"), 8.5)
                self.assertIsNone(cache("unknown"))
                run.assert_not_called()
                for i in range(len(invalid)):
                    self.assertEqual(cache(f"bad-{i}"), 4.25)
                self.assertEqual(run.call_count, len(invalid))
            # Strict input: Python's default decoder would otherwise accept NaN.
            def reject(value):
                raise AssertionError(f"invalid JSON constant {value}")
            data = json.loads(path.read_text(), parse_constant=reject)
            self.assertEqual(data["known"], 8.5)
            self.assertIsNone(data["unknown"])
            self.assertTrue(all(data[f"bad-{i}"] == 4.25 for i in range(len(invalid))))

    def test_nonfinite_nonpositive_or_failed_probe_is_unknown_and_strict_json(self):
        for output, status in (("nan", 0), ("Infinity", 0), ("-Infinity", 0),
                               ("0", 0), ("-0.0", 0), ("-3", 0), ("N/A", 0),
                               ("", 0), ("12.5", 1), ("1e9999", 0)):
            with self.subTest(output=output, status=status), TemporaryDirectory() as tmp:
                path = Path(tmp) / "cache.json"
                with patch("opendubstage.mix.transitions.subprocess.run",
                           return_value=result(output, status)) as run:
                    cache = ProbeCache(path)
                    self.assertIsNone(cache("fixture"))
                    self.assertIsNone(cache("fixture"))
                run.assert_called_once()
                self.assertEqual(path.read_text().strip().replace("\n", "").replace(" ", ""),
                                 '{"fixture":null}')

    def test_probe_exception_cached_as_unknown_and_reloaded_without_probe(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "cache.json"
            with patch("opendubstage.mix.transitions.subprocess.run",
                       side_effect=OSError("synthetic failure")) as run:
                self.assertIsNone(ProbeCache(path)("fixture"))
                self.assertIsNone(ProbeCache(path)("fixture"))
                run.assert_called_once()

    def test_successful_probe_keeps_numeric_duration_and_memoization(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "cache.json"
            with patch("opendubstage.mix.transitions.subprocess.run",
                       return_value=result("10.125\n")) as run:
                self.assertEqual(ProbeCache(path)("fixture"), 10.125)
                self.assertEqual(ProbeCache(path)("fixture"), 10.125)
                run.assert_called_once()


if __name__ == "__main__":
    unittest.main()
