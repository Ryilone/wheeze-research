"""Exercise the SVG using invented confusion matrices only."""

import unittest
from itertools import combinations
from xml.etree import ElementTree as ET

from wheeze.confirmation_figure import figure


_NS = "{http://www.w3.org/2000/svg}"


def _counts(tp, fp, positives=40, negatives=110):
    return {"tp": tp, "fp": fp, "fn": positives - tp, "tn": negatives - fp}


def _texts(root):
    return [node.text for node in root.iter(_NS + "text")]


def _bars(root):
    return [node for node in root.iter(_NS + "rect") if node.get("height") == "10"]


def _bounds(node):
    """Approximate text ink bounds without relying on a browser or system fonts."""
    size = float(node.get("font-size"))
    if "textLength" in node.attrib:
        width = float(node.get("textLength"))
    else:
        width = size * sum(
            1.0 if c in "WMwm%@" else 0.8 if c.isupper() else
            0.36 if c in " ilj.,'" else 0.63 for c in node.text
        )
    offset = {"start": 0, "middle": 0.5, "end": 1}[node.get("text-anchor")]
    left = float(node.get("x")) - width * offset
    baseline = float(node.get("y"))
    return left, baseline - 0.85 * size, left + width, baseline + 0.25 * size


def _contrast(first, second):
    def luminance(color):
        channels = (int(color[i:i + 2], 16) / 255 for i in (1, 3, 5))
        linear = (v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in channels)
        return sum(w * v for w, v in zip((0.2126, 0.7152, 0.0722), linear))

    dark, light = sorted((luminance(first), luminance(second)))
    return (light + 0.05) / (dark + 0.05)


class ConfirmationFigureTest(unittest.TestCase):
    def test_order_accessibility_and_escaping(self):
        special = 'A <B> & "C" \'D\''
        rows = {"V4 strict": _counts(10, 2), special: _counts(3, 0), "V2 ensemble": _counts(20, 10)}
        svg = figure(rows)
        self.assertEqual(svg, figure(rows))
        root = ET.fromstring(svg)
        self.assertEqual(root.tag, _NS + "svg")
        self.assertEqual(root.get("role"), "img")
        title = root.find(_NS + "title")
        desc = root.find(_NS + "desc")
        self.assertEqual(root.get("aria-labelledby"), title.get("id"))
        self.assertEqual(root.get("aria-describedby"), desc.get("id"))
        self.assertIn("Wheeze", title.text)
        self.assertIn("Research only", desc.text)
        self.assertIn("True positives 10. False positives 2. Missed wheezes 30.", desc.text)
        self.assertIn(special, desc.text)
        self.assertEqual([s for s in _texts(root) if s in rows], list(rows))
        self.assertIn("150 breathing cycles · 40 with wheeze · 110 without", _texts(root))
        self.assertIn("&lt;B&gt; &amp; &quot;C&quot; &#x27;D&#x27;", svg)
        elements = {_NS + t for t in ("svg", "title", "desc", "g", "rect", "text", "path")}
        for node in root.iter():
            self.assertIn(node.tag, elements)
            self.assertFalse(any("href" in k or k.startswith("on") for k in node.attrib))

    def test_contrast_on_both_backgrounds(self):
        root = ET.fromstring(figure({"Example": _counts(8, 4)}))
        background, heading, track, fill = root.iter(_NS + "rect")
        for node in root.iter(_NS + "text"):
            for surface in (background, heading):
                self.assertGreaterEqual(_contrast(node.get("fill"), surface.get("fill")), 4.5)
        self.assertGreaterEqual(_contrast(track.get("fill"), fill.get("fill")), 3)

    def test_precision_and_recall_have_distinct_denominators(self):
        root = ET.fromstring(figure({"Example": _counts(12, 4)}))
        expected = ["12 of 16", "75.0% precision", "4", "28", "12 of 40", "30.0%"]
        self.assertEqual(_texts(root)[-6:], expected)
        track, fill = _bars(root)
        self.assertAlmostEqual(float(fill.get("width")) / float(track.get("width")), 0.3)

    def test_one_correct_call_gets_only_a_small_recall_bar(self):
        root = ET.fromstring(figure({"Single call": _counts(1, 0)}))
        expected = ["1 of 1", "100% precision", "0", "39", "1 of 40", "2.5%"]
        self.assertEqual(_texts(root)[-6:], expected)
        self.assertIn("1 call.", root.find(_NS + "desc").text)
        track, fill = _bars(root)
        self.assertAlmostEqual(float(fill.get("width")) / float(track.get("width")), 1 / 40)

    def test_zero_calls_are_distinct_from_wrong_calls(self):
        root = ET.fromstring(figure({"Silent": _counts(0, 0), "Wrong": _counts(0, 3)}))
        self.assertIn("0 calls", _texts(root))
        self.assertEqual(_texts(root).count("Precision undefined"), 1)
        self.assertIn("0 of 3", _texts(root))
        self.assertIn("0% precision", _texts(root))
        self.assertEqual(_texts(root).count("0%"), 2)
        self.assertEqual(len(_bars(root)), 2)

    def test_no_actual_wheezes_have_no_recall_bar(self):
        root = ET.fromstring(figure({"Example": _counts(0, 1, positives=0)}))
        self.assertIn("0% precision", _texts(root))
        self.assertIn("No wheezes", _texts(root))
        self.assertIn("Undefined", _texts(root))
        self.assertEqual(_bars(root), [])

    def test_rounding_preserves_nonzero_errors_and_hits(self):
        rows = {"Near all": _counts(9999, 1, 10000), "Near zero": _counts(1, 0, 10000)}
        root = ET.fromstring(figure(rows))
        self.assertIn(">99.9% precision", _texts(root))
        self.assertIn(">99.9%", _texts(root))
        self.assertIn("<0.1%", _texts(root))
        base, almost_all, _, tiny = [float(node.get("width")) for node in _bars(root)]
        self.assertGreater(tiny, 0)
        self.assertLess(almost_all, base)

    def test_invalid_or_incomparable_rows(self):
        for rows in [
            {},
            {"": _counts(2, 0)},
            {"bad\x00name": _counts(2, 0)},
            {"A": _counts(1, 0), "B": _counts(1, 0, 41, 109)},
            {"A": _counts(1, 0), "B": _counts(1, 0, 40, 90)},
            {"A": _counts(41, 0)},
            {"A": _counts(1.5, 0)},
            {"A": _counts(True, 0)},
            {"A": {"tp": 1}},
        ]:
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                figure(rows)

    def test_layout_from_three_to_six_models(self):
        labels = ["V2 ensemble", "V3 transfer", "V4 primary", "V4 strict", "V4 confirmation", "W" * 23]
        rows = {name: _counts(tp, fp, 10000, 10000) for name, tp, fp in zip(
            labels, [500, 0, 1, 10000, 9999, 8750], [300, 0, 0, 10000, 1, 2000]
        )}
        for n in range(3, 7):
            root = ET.fromstring(figure({k: rows[k] for k in labels[:n]}))
            width, height = int(root.get("width")), int(root.get("height"))
            self.assertEqual(root.get("viewBox"), f"0 0 {width} {height}")
            self.assertTrue(900 <= width <= 1100)
            boxes = [(node.text, _bounds(node)) for node in root.iter(_NS + "text")]
            for node in _bars(root):
                x, y, w, h = [float(node.get(k)) for k in ("x", "y", "width", "height")]
                boxes.append(("bar", (x, y, x + w, y + h)))
            for text, (l, t, r, b) in boxes:
                self.assertTrue(0 <= l < r <= width and 0 <= t < b <= height, text)
            for (s, a), (t, b) in combinations(boxes, 2):
                if s == t == "bar":  # The fill lies on its own track.
                    continue
                self.assertTrue(
                    a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1],
                    f"{s} {a} overlaps {t} {b}",
                )


if __name__ == "__main__":
    unittest.main()
