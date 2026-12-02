import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

import app as solaris_app
from flare_analysis import analyze_flux_records


class FlareAnalysisTests(unittest.TestCase):
    start_time = datetime(2026, 1, 1, tzinfo=timezone.utc)

    def make_records(self, fluxes):
        return [
            {
                "time_utc": (self.start_time + timedelta(minutes=index)).isoformat(),
                "xrsb_flux": flux,
            }
            for index, flux in enumerate(fluxes)
        ]

    def analyze(self, fluxes, age_minutes=0):
        records = self.make_records(fluxes)
        latest_time = self.start_time + timedelta(minutes=len(fluxes) - 1)
        return analyze_flux_records(
            records,
            now_utc=latest_time + timedelta(minutes=age_minutes),
        )

    def test_quiet_preflare_rising_peak_decay_and_recovery_stages(self):
        baseline = [1e-7] * 70
        cases = [
            (baseline, "QUIET / BACKGROUND"),
            (
                baseline + [1.22e-7, 1.24e-7, 1.26e-7, 1.28e-7, 1.30e-7, 1.32e-7],
                "PRE-FLARE / POSSIBLE RISE",
            ),
            (
                baseline + [2e-7, 2.5e-7, 3e-7],
                "RISING PHASE",
            ),
            (
                baseline + [2e-7, 3e-7, 4e-7, 4e-7],
                "PEAK PHASE",
            ),
            (
                baseline + [2e-7, 3e-7, 4e-7, 4e-7, 4e-7, 4e-7],
                "PEAK PHASE",
            ),
            (
                baseline + [2e-7, 3e-7, 4e-7, 3.8e-7, 3.5e-7],
                "DECAY PHASE",
            ),
            (
                baseline
                + [2e-7, 3e-7, 4e-7, 3.8e-7, 3.5e-7]
                + [1.4e-7] * 5,
                "RECOVERY PHASE",
            ),
        ]

        for fluxes, expected_stage in cases:
            with self.subTest(expected_stage=expected_stage):
                result = self.analyze(fluxes)
                self.assertTrue(result["available"])
                self.assertEqual(result["current_stage"], expected_stage)

    def test_recovered_event_has_observed_duration_and_returned_stage(self):
        fluxes = (
            [1e-7] * 70
            + [2e-7, 3e-7, 4e-7, 3.8e-7, 3.5e-7]
            + [1.4e-7] * 10
        )

        result = self.analyze(fluxes)

        self.assertEqual(result["current_stage"], "RETURNED TO BACKGROUND")
        self.assertEqual(result["recovery_status"], "RECOVERED")
        self.assertEqual(
            result["latest_event"]["recovery_status"],
            "RECOVERED",
        )
        self.assertEqual(
            result["latest_event"]["observed_recovery_duration_minutes"],
            11,
        )
        self.assertFalse(result["latest_event"]["right_censored"])

    def test_recovery_confirmation_does_not_cross_a_data_gap(self):
        fluxes = (
            [1e-7] * 70
            + [2e-7, 3e-7, 4e-7, 3.8e-7, 3.5e-7]
            + [1.4e-7] * 5
        )
        records = self.make_records(fluxes)
        for record in records[80:]:
            timestamp = datetime.fromisoformat(record["time_utc"])
            record["time_utc"] = (timestamp + timedelta(minutes=2)).isoformat()

        result = analyze_flux_records(
            records,
            now_utc=datetime.fromisoformat(records[-1]["time_utc"]),
        )

        self.assertEqual(result["current_stage"], "RECOVERY PHASE")
        self.assertEqual(
            result["latest_event"]["recovery_status"],
            "RIGHT-CENSORED / INCOMPLETE",
        )
        self.assertIsNone(
            result["latest_event"]["observed_recovery_duration_minutes"]
        )

    def test_stale_insufficient_and_unavailable_data_are_not_classified(self):
        stale = self.analyze([1e-7] * 70, age_minutes=16)
        insufficient = self.analyze([1e-7] * 20)
        unavailable = analyze_flux_records([], now_utc=self.start_time)

        for result in (stale, insufficient, unavailable):
            self.assertEqual(
                result["current_stage"],
                "UNKNOWN / INSUFFICIENT DATA",
            )
        self.assertEqual(stale["data_status"], "STALE")
        self.assertEqual(stale["advisory_category"], "STALE_DATA")
        self.assertEqual(
            stale["recovery_status"],
            "STALE DATA - CURRENT RECOVERY UNKNOWN",
        )
        self.assertEqual(insufficient["data_status"], "INSUFFICIENT_DATA")
        self.assertEqual(unavailable["data_status"], "DATA_UNAVAILABLE")


class FlareApiTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.original_live_file = solaris_app.GOES_LIVE_FILE
        solaris_app.GOES_LIVE_FILE = Path(self.temporary_directory.name) / "goes.json"
        self.client = solaris_app.app.test_client()

    def tearDown(self):
        solaris_app.GOES_LIVE_FILE = self.original_live_file
        self.temporary_directory.cleanup()

    def test_missing_live_data_returns_safe_json_errors(self):
        for endpoint in ("/api/flare-stage", "/api/flare-recovery"):
            with self.subTest(endpoint=endpoint):
                response = self.client.get(endpoint)
                self.assertEqual(response.status_code, 503)
                self.assertFalse(response.get_json()["available"])
                self.assertNotIn(
                    self.temporary_directory.name,
                    response.get_data(as_text=True),
                )

        live_file = Path(solaris_app.GOES_LIVE_FILE)
        live_file.write_text("{", encoding="utf-8")
        invalid = self.client.get("/api/flare-stage")
        self.assertEqual(invalid.status_code, 503)
        self.assertIn("could not be read", invalid.get_json()["error"])

    def test_stage_and_recovery_endpoints_return_live_series(self):
        start = datetime.now(timezone.utc) - timedelta(minutes=70)
        measurements = [
            {
                "time_tag": (start + timedelta(minutes=index)).isoformat(),
                "satellite": "18",
                "energy": "0.1-0.8nm",
                "flux": 1e-7,
            }
            for index in range(70)
        ]
        Path(solaris_app.GOES_LIVE_FILE).write_text(
            json.dumps(measurements),
            encoding="utf-8",
        )

        stage_response = self.client.get("/api/flare-stage")
        recovery_response = self.client.get("/api/flare-recovery")

        self.assertEqual(stage_response.status_code, 200)
        self.assertEqual(recovery_response.status_code, 200)
        stage = stage_response.get_json()
        recovery = recovery_response.get_json()
        self.assertEqual(stage["current_stage"], "QUIET / BACKGROUND")
        self.assertEqual(stage["advisory_category"], "NORMAL_MONITORING")
        self.assertEqual(len(recovery["series"]), 70)
        self.assertEqual(recovery["series"][-1]["stage"], "QUIET / BACKGROUND")


if __name__ == "__main__":
    unittest.main()
