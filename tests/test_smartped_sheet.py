"""Tests for sheet.py. Every workbook is synthetic and built in memory."""

import io
import traceback
import unittest
from zipfile import ZipFile

from smartped.sheet import WorkbookError, rows, sheets

MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
LINKS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
STRICT_MAIN = "http://purl.oclc.org/ooxml/spreadsheetml/main"
STRICT_LINKS = "http://purl.oclc.org/ooxml/officeDocument/relationships"
SHARED = "<si><t>plain</t></si>"


def relation(number, kind, target, extra="", links=LINKS):
    return f'<Relationship Id="r{number}" Type="{links}/{kind}" Target="{target}" {extra}/>'


def book(data="", shared=SHARED, target="worksheets/one.xml", extra="", prefix="",
         more="", main=MAIN, links=LINKS, leave_out=()):
    """Build a workbook with worksheets First and Second and a chart sheet."""
    relations = (
        relation(1, "worksheet", target, extra, links)
        + relation(2, "worksheet", "/xl/worksheets/two.xml", links=links)
        + relation(3, "chartsheet", "chartsheets/chart.xml", links=links)
        + more
    )
    if shared is None:
        leave_out = ("xl/sharedStrings.xml",)
    else:
        relations += relation(4, "sharedStrings", "sharedStrings.xml", links=links)
    names = "".join(f'<sheet name="{name}" sheetId="{i}" r:id="r{i}"/>'
                    for i, name in enumerate(("First", "Second", "Chart"), 1))
    second = '<row r="1"><c r="A1"><v>2</v></c></row>'
    parts = {
        "_rels/.rels": f"<Relationships>{relation(1, 'officeDocument', 'xl/workbook.xml')}</Relationships>",
        "xl/workbook.xml": f'<workbook xmlns="{main}" xmlns:r="{links}"><sheets>{names}</sheets></workbook>',
        "xl/_rels/workbook.xml.rels": f"<Relationships>{relations}</Relationships>",
        "xl/sharedStrings.xml": f'<sst xmlns="{main}">{shared}</sst>',
        "xl/worksheets/one.xml":
            f'{prefix}<worksheet xmlns="{main}"><sheetData>{data}</sheetData></worksheet>',
        "xl/worksheets/two.xml":
            f'<worksheet xmlns="{main}"><sheetData>{second}</sheetData></worksheet>',
    }
    stream = io.BytesIO()
    with ZipFile(stream, "w") as archive:
        for name, text in parts.items():
            if name not in leave_out:
                archive.writestr(name, text)
    return stream


def row(cells, number=1):
    return f'<row r="{number}">{cells}</row>'


class ReadingTests(unittest.TestCase):
    def cells(self, cells, **options):
        return rows(book(row(cells), **options), "First")

    def test_names_keep_order_and_skip_chart_sheets(self):
        self.assertEqual(sheets(book()), ["First", "Second"])

    def test_relative_absolute_and_dotted_targets(self):
        cell = '<c r="A1"><v>1</v></c>'
        for target in ("worksheets/one.xml", "/xl/worksheets/one.xml", "../xl/worksheets/one.xml"):
            with self.subTest(target=target):
                workbook = book(row(cell), target=target)
                self.assertEqual(rows(workbook, "First"), [{"A": "1"}])
                self.assertEqual(rows(workbook, "Second"), [{"A": "2"}])

    def test_strict_namespaces(self):
        found = self.cells('<c r="A1" t="s"><v>0</v></c>', main=STRICT_MAIN, links=STRICT_LINKS)
        self.assertEqual(found, [{"A": "plain"}])

    def test_gaps_order_and_empty_rows(self):
        data = (
            row('<c r="A1"><v>1</v></c><c r="C1"><v>3</v></c><c r="AA1"><v>27</v></c>')
            + row("", 2) + row('<c r="A3" s="4"/><c r="B3" t="s"/>', 3)
            + row('<c r="B9"><v>0</v></c>', 9)
        )
        self.assertEqual(rows(book(data), "First"), [{"A": "1", "C": "3", "AA": "27"}, {"B": "0"}])

    def test_shared_strings(self):
        shared = (
            SHARED + "<si><r><t>rich </t></r><r><rPr><b/></rPr><t>text</t></r>"
            "<rPh sb='0' eb='1'><t>guide</t></rPh></si><si><t> a_x000A_b </t></si><si><t/></si>"
        )
        cells = "".join(f'<c r="{c}1" t="s"><v>{i}</v></c>' for i, c in enumerate("ABCD"))
        self.assertEqual(self.cells(cells, shared=shared),
                         [{"A": "plain", "B": "rich text", "C": " a\nb "}])

    def test_inline_strings_without_a_shared_string_part(self):
        data = row('<c r="A1" t="inlineStr"><is><t>one</t></is></c>'
                   '<c r="B1" t="inlineStr"><is><r><t>t</t></r><r><t>wo</t></r></is></c>')
        self.assertEqual(rows(book(data, shared=None), "First"), [{"A": "one", "B": "two"}])

    def test_literals_stay_as_stored(self):
        cells = ('<c r="A1"><v>1.50</v></c><c r="B1" t="n"><v>1E-3</v></c>'
                 '<c r="C1" t="b"><v>1</v></c><c r="D1" t="e"><v>#N/A</v></c>')
        self.assertEqual(self.cells(cells), [{"A": "1.50", "B": "1E-3", "C": "1", "D": "#N/A"}])

    def test_formulas_use_the_cached_value_only(self):
        cells = ('<c r="A1"><f>1+1</f><v>99</v></c>'
                 '<c r="B1" t="str"><f>"a"</f><v>cached</v></c>'
                 '<c r="C1" t="str"><f>""</f><v></v></c>')
        self.assertEqual(self.cells(cells), [{"A": "99", "B": "cached"}])

    def test_unused_external_links_are_ignored(self):
        link = relation(9, "externalLink", "https://example.invalid/x", 'TargetMode="External"')
        self.assertEqual(self.cells('<c r="A1"><v>1</v></c>', more=link), [{"A": "1"}])


class ErrorTests(unittest.TestCase):
    def fails(self, path, name="First"):
        """Check the failure and that its full traceback does not leak SECRET."""
        with self.assertRaises(WorkbookError) as caught:
            rows(path, name)
        shown = "".join(traceback.format_exception(caught.exception))
        self.assertNotIn("SECRET", shown)

    def test_unsafe_or_missing_targets(self):
        for target in ("../../SECRET.xml", "/etc/SECRET", "file:/SECRET", "worksheets/SECRET.xml"):
            with self.subTest(target=target):
                self.fails(book(target=target))
        self.fails(book(target="https://example.invalid/SECRET", extra='TargetMode="External"'))

    def test_bad_cells(self):
        for cells in (
            '<c r="A1"><f>SECRET</f></c>',
            '<c r="A1" t="s"><v>SECRET</v></c>',
            '<c r="A1" t="s"><v>-1</v></c>',
            '<c r="A1" t="s"><v>1</v></c>',
            '<c><v>SECRET</v></c>',
            '<c r="SECRET"><v>1</v></c>',
            '<c r="A1"><v>SECRET</v></c><c r="A1"><v>2</v></c>',
        ):
            with self.subTest(cells=cells):
                self.fails(book(row(cells)))

    def test_entities_are_refused(self):
        prefix = '<!DOCTYPE x [<!ENTITY e SYSTEM "file:/SECRET">]>'
        self.fails(book(row('<c r="A1" t="str"><v>&e;</v></c>'), prefix=prefix))

    def test_unreadable_files_and_unknown_names(self):
        self.fails("/nonexistent/SECRET.xlsx")
        self.fails(io.BytesIO(b"SECRET"))
        self.fails(book("<SECRET>"))
        self.fails(book(leave_out=("xl/sharedStrings.xml",)))
        self.fails(book(), "SECRET")
        self.fails(book(), "Chart")


if __name__ == "__main__":
    unittest.main()
