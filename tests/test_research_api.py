import tempfile
import unittest
from pathlib import Path

import app as solaris_app


class ResearchApiTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.original_research_dir = solaris_app.RESEARCH_DIR
        solaris_app.RESEARCH_DIR = Path(self.temporary_directory.name)
        self.client = solaris_app.app.test_client()

    def tearDown(self):
        solaris_app.RESEARCH_DIR = self.original_research_dir
        self.temporary_directory.cleanup()

    def test_dataset_endpoint_reads_and_types_source_values(self):
        dataset = Path(self.temporary_directory.name) / "false_alarm_model_comparison.csv"
        dataset.write_text(
            "model,test_false_positive,false_alarm_rate,official_alert\n"
            "baseline,7,0.25,False\n",
            encoding="utf-8",
        )

        response = self.client.get("/api/research/false_alarm_comparison")

        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertTrue(body["available"])
        self.assertEqual(body["row_count"], 1)
        self.assertEqual(
            body["rows"][0],
            {
                "model": "baseline",
                "test_false_positive": 7,
                "false_alarm_rate": 0.25,
                "official_alert": False,
            },
        )
        self.assertNotIn(self.temporary_directory.name, response.get_data(as_text=True))

    def test_aggregate_endpoint_reports_partial_data(self):
        directory = Path(self.temporary_directory.name)
        (directory / "false_prediction_summary.csv").write_text(
            "model,test_true_positive\nbaseline,3\n",
            encoding="utf-8",
        )
        (directory / "false_prediction_analysis_report.txt").write_text(
            "Report content",
            encoding="utf-8",
        )

        response = self.client.get("/api/research")

        self.assertEqual(response.status_code, 200)
        body = response.get_json()
        self.assertTrue(body["available"])
        self.assertEqual(body["status"], {"available_files": 2, "total_files": 7})
        self.assertEqual(body["datasets"]["false_predictions"]["rows"][0]["test_true_positive"], 3)
        self.assertEqual(body["report"]["text"], "Report content")
        self.assertFalse(body["datasets"]["noaa_classification"]["available"])

    def test_missing_empty_and_invalid_csv_return_safe_json_errors(self):
        directory = Path(self.temporary_directory.name)
        filename = directory / "false_prediction_summary.csv"

        missing = self.client.get("/api/research/false_predictions")
        self.assertEqual(missing.status_code, 503)
        self.assertIn("missing", missing.get_json()["error"].lower())

        filename.write_text("", encoding="utf-8")
        empty = self.client.get("/api/research/false_predictions")
        self.assertEqual(empty.status_code, 503)
        self.assertIn("empty", empty.get_json()["error"].lower())

        filename.write_bytes(b"\xff")
        invalid = self.client.get("/api/research/false_predictions")
        self.assertEqual(invalid.status_code, 503)
        self.assertIn("parsed", invalid.get_json()["error"].lower())

    def test_unknown_dataset_is_rejected(self):
        response = self.client.get("/api/research/not-a-dataset")

        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.get_json()["error"], "Unknown research dataset.")


if __name__ == "__main__":
    unittest.main()
