"""The offline entry point uses only source files and aggregate reports."""

import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from xml.etree import ElementTree

from examples.overview import cutoff_limit, precision_gap
from examples.result_charts import cell, measurements
from examples.verify_reports import check_baseline


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


class OverviewTests(unittest.TestCase):
    def run_cli(self, *args, directory=REPORTS, ok=True):
        result = subprocess.run(
            [sys.executable, "-B", "-S", "-m", "examples.overview", "--report-dir", directory, *args],
            cwd=ROOT, capture_output=True,
        )
        self.assertEqual(result.returncode, 0 if ok else 1, result.stderr)
        if not ok:
            self.assertFalse(result.stdout)
            self.assertNotIn(b"Traceback", result.stderr)
        return (result.stdout if ok else result.stderr).decode()

    def test_checked_counts_and_distinct_units(self):
        output = self.run_cli()
        for label in ("Logistic regression", "Timed primary", "Transfer", "ICBHI ensemble"):
            self.assertIn(label, output)
        self.assertIn("at least 431 detections", output)
        self.assertIn("606/647 (about 93.66%)", output)
        self.assertIn("7 more detections and 410 fewer false calls", output)
        self.assertIn("at least 404 fewer false calls", output)
        self.assertIn("leave 138 false calls", output)
        self.assertIn("at most 75.83% precision", output)
        self.assertIn("SPRSound events  |  Strict  |  2 of 2 calls correct  |  304 of 306", output)
        self.assertIn("SMART-Ped recordings  |  Strict  |  2 of 2 calls correct  |  269 of 271", output)
        self.assertIn("SPRSound 2023–2025", output)
        self.assertIn("14,104 events from 571 children  |  810 wheezes", output)
        self.assertIn("Challenger primary 628 2351 182 10943 21.08% 77.53% 82.04% 439",
                      " ".join(output.split()))
        self.assertIn("Challenger strict 10 0 800 13294 100.00% 1.23% 94.33% 8",
                      " ".join(output.split()))
        self.assertIn("at least 587 wheezes requires at least 248 false calls", output)
        self.assertIn("245 detections at 100% precision and 251 at 99% or better", output)
        self.assertIn("No models were retrained", output)

    def test_later_reports_are_checked_before_printing_any_metrics(self):
        with TemporaryDirectory() as tmp:
            copy = Path(tmp) / "reports"
            shutil.copytree(REPORTS, copy)
            svg = copy / "replication.svg"
            svg.write_text("<svg/>")
            self.assertIn("Replication figure differs", self.run_cli(directory=copy, ok=False))
            shutil.copyfile(REPORTS / svg.name, svg)
            audit = copy / "replication_audit.json"
            contents = json.loads(audit.read_bytes())
            contents["inputs_sha256"] = "0" * 64
            audit.write_text(json.dumps(contents))
            self.assertIn("Patch audit does not match", self.run_cli(directory=copy, ok=False))
            self.assertIn("Patch audit does not match", self.run_cli("--html", directory=copy, ok=False))

    def test_portable_page_contains_only_offline_charts(self):
        page = self.run_cli("--html")
        self.assertIn("430 detections with zero false calls", page)
        self.assertIn("kept 420 of transfer’s detections, lost 10 and gained 4", page)
        self.assertTrue(page.startswith("<!doctype html>"))
        self.assertIn("default-src 'none'", page)
        for marker in ("<script", "src=", "href=", "url(", "http:", "https:", "base64",
                       ".wav", "file://", "sha256", str(ROOT)):
            self.assertNotIn(marker, page)
        self.assertEqual(page.count("<details"), 8)
        self.assertEqual(page.count("</details>"), 8)
        self.assertEqual(page.count("<table "), 8)
        self.assertEqual(page.count('role="columnheader"'), 8 * 4)
        self.assertEqual(page.count('role="rowheader"') * 3, page.count('role="cell"'))
        self.assertNotIn("display:none", page.replace(" ", ""))
        self.assertIn("clip-path:inset(50%)", page)
        for accuracy in ("78.91", "78.59", "94.26", "93.45", "97.96", "88.06", "81.93"):
            self.assertIn(f"Always predicting no wheeze gives {accuracy}% accuracy", page)
        self.assertIn("2,873 cycles · 49 patients · 606 positive", page)
        self.assertIn("21 of 26 detected · 24 of 49 with false calls", page)
        self.assertIn("1,500 recordings · 209 patients · 271 positive", page)
        self.assertIn("1,429 events · 41 patients · 306 positive", page)
        self.assertEqual(page.count("The strict rule made 2 calls in 2 children."), 2)
        self.assertEqual(page.count("cannot establish perfect precision on new patients."), 2)
        self.assertIn("cannot diagnose disease", " ".join(page.split()))

    def test_portable_page_distinguishes_perfect_and_missing_precision(self):
        page = self.run_cli("--html")
        pooled = page.split("<summary>SPRSound 2023–2025")[1].split("<summary>SPRSound 2023<")[0]
        self.assertIn('10 true · 0 false · 800 missed</small></th><td role="cell">100.00%', pooled)
        self.assertIn('<td role="cell">1.23%', pooled)
        self.assertIn("missed every wheeze in 79 of 87", pooled)
        self.assertIn("no calls in 2025", pooled)
        self.assertIn("700 false calls and the new one made 828", pooled)
        self.assertIn("78.29% to 75.32%", pooled)
        self.assertIn("-0.70 to +11.16 percentage points", pooled)
        last = page.split("<summary>SPRSound 2025")[1].split("</details>")[0]
        self.assertIn('0 true · 0 false · 467 missed</small></th><td role="cell">Undefined</td>'
                      '<td role="cell">0.00%', last)
        self.assertNotIn('<td role="cell">100.00%', last)

    def test_chart_rejects_invalid_rates_and_mixed_denominators(self):
        for bad in (float("nan"), -0.1, 1.1):
            with self.assertRaises(ValueError):
                cell(bad)
        entry = {"confusion": {"tp": 0, "fp": 0, "fn": 1, "tn": 9},
                 "metrics": {"precision": None, "sensitivity": 0, "accuracy": 0.9}}
        result = measurements("<rule>", entry, 10, 1)
        self.assertIn("&lt;rule&gt;", result)
        self.assertIn('<td role="cell">Undefined</td>', result)
        for total, positive in [(11, 1), (10, 2)]:
            with self.assertRaisesRegex(ValueError, "cohorts"):
                measurements("rule", entry, total, positive)
        entry["metrics"]["precision"] = 1
        with self.assertRaisesRegex(ValueError, "disagrees"):
            measurements("rule", entry, 10, 1)

    def test_patient_totals_on_the_chart_require_consistent_diagnostics(self):
        transfer = json.loads((REPORTS / "transfer.json").read_bytes())
        for field, invalid in [("patients_with_true_positives", 2),
                               ("patients_with_false_positives", 0),
                               ("patients_with_wheeze_missed_entirely", 0),
                               ("patients_with_predictions", 50),
                               ("mean_patient_sensitivity", 0.99)]:
            for model in ("logistic_baseline", "ensemble"):
                data = json.loads((REPORTS / "metrics.json").read_bytes())
                result = data if model == "ensemble" else data[model]
                result["diagnostics"][field] = invalid
                with self.subTest(model=model, field=field):
                    with self.assertRaisesRegex(ValueError, "patient diagnostics"):
                        check_baseline(data, transfer)
        # A plausible but different ensemble mean is inconsistent with the transfer replay.
        data = json.loads((REPORTS / "metrics.json").read_bytes())
        data["diagnostics"]["mean_patient_sensitivity"] = 0.5
        with self.assertRaisesRegex(ValueError, "did not reproduce"):
            check_baseline(data, transfer)

    def test_cutoff_bound_requires_retaining_the_existing_false_calls(self):
        transfer = dict(tp=3, fn=2)
        for tp, fp, expected in [(3, 1, True), (4, 1, False), (0, 0, False), (2, 0, False)]:
            with self.subTest(tp=tp, fp=fp):
                text = cutoff_limit(dict(tp=tp, fn=5 - tp, fp=fp), transfer)
                self.assertEqual("5/6" in text, expected)
        self.assertIn("all wheezes", cutoff_limit(dict(tp=2, fn=3, fp=1), dict(tp=5, fn=0)))
        with self.assertRaisesRegex(ValueError, "Mismatched"):
            cutoff_limit(dict(tp=3, fn=0, fp=2), transfer)

    def test_optimistic_bound_only_corrects_errors_on_one_device(self):
        for positive, fewer in ((98, 5), (99, 4), (197, 4), (198, 3)):
            row = {"confusion": dict(tp=7, fp=5, fn=positive-7),
                   "by_device": {"Litt3200": {"confusion": dict(fn=2, fp=4)}}}
            result = precision_gap(row, dict(tp=8, fn=positive-8))
            self.assertIn(f"at least {fewer} fewer false calls", result)
            self.assertIn("at most 90.00% precision", result)
        with self.assertRaisesRegex(ValueError, "same cohort"):
            precision_gap(row, dict(tp=1, fn=2))

    def test_figure_matches_and_covers_only_scored_rules(self):
        svg = self.run_cli("--svg")
        self.assertEqual(svg.encode(), (REPORTS / "overview.svg").read_bytes())
        description = ElementTree.fromstring(svg).findtext("{*}desc")
        self.assertIn("2,873 breathing cycles", description)
        self.assertIn("Logistic regression. 727 calls.", description)
        self.assertNotIn("Same-time agreement", description)
        result = json.loads((REPORTS / "challenge.json").read_bytes())["decisions"]["precision"]
        self.assertIn(f'Refit margin. {result["calls"]} calls.', description)
        self.assertNotIn("SPRSound", description)
        self.assertNotIn("SMART-Ped", description)

    def test_reports_are_checked_before_printing_any_metrics(self):
        with TemporaryDirectory() as tmp:
            copy = Path(tmp) / "reports"
            shutil.copytree(REPORTS, copy)
            (copy / "overview.svg").write_text("<svg/>")
            self.assertIn("Overview figure differs", self.run_cli(directory=copy, ok=False))
            (copy / "smartped.json").write_text("{}")
            self.assertIn("Cannot verify", self.run_cli("--svg", directory=copy, ok=False))
