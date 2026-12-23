"""Small reader for known, checksum-verified .xlsx split and label files.

Values come back as the text stored in the file. Numbers are not reformatted,
dates stay as serial numbers, booleans are "1" or "0", and Excel errors keep
their text, such as "#N/A". Formulas are never evaluated: only the value cached
by the program that saved the file is used. Only archive members are read, so
nothing is extracted to disk or fetched. Error messages are fixed text, with no
cell values, sheet names or file names.
"""

import posixpath
import re
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from zipfile import ZipFile


class WorkbookError(ValueError):
    """The workbook is damaged or uses something this reader does not support."""


def sheets(path) -> list[str]:
    """Return worksheet names in workbook order, including hidden worksheets."""
    with _open(path) as archive:
        return list(_workbook(archive)[0])


def rows(path, sheet_name: str) -> list[dict[str, str]]:
    """Return one {column letters: text} dict per nonempty row, in file order.

    Empty cells are left out, so gaps never shift later columns.
    """
    with _open(path) as archive:
        worksheets, strings_part = _workbook(archive)
        if sheet_name not in worksheets:
            raise WorkbookError("worksheet not found")
        strings = []
        if strings_part:
            strings = [_text(item) for item in _xml(archive, strings_part).findall("{*}si")]
        sheet = _xml(archive, worksheets[sheet_name])
        found = (_row(row, strings) for row in sheet.findall("{*}sheetData/{*}row"))
        return [row for row in found if row]


@contextmanager
def _open(path):
    try:
        with ZipFile(path) as archive:
            yield archive
    except WorkbookError:
        raise
    except Exception:  # library messages can contain file or member names
        raise WorkbookError("workbook could not be read") from None


def _xml(archive, part):
    data = archive.read(part)
    if b"<!DOCTYPE" in data:  # not allowed in .xlsx, and the way to define entities
        raise WorkbookError("document type declarations are not allowed")
    return ET.fromstring(data)


def _relations(archive, part):
    """Map relationship id to (kind, archive member) for one part."""
    folder, name = posixpath.split(part)
    root = _xml(archive, posixpath.join(folder, "_rels", name + ".rels"))
    found = {}
    for relation in root.findall("{*}Relationship"):
        if relation.get("TargetMode") != "External":
            # Joining from "/" handles both target forms and stops ".." at the archive root.
            target = posixpath.normpath(posixpath.join("/", folder, relation.get("Target")))
            kind = relation.get("Type").rsplit("/", 1)[-1]
            found[relation.get("Id")] = (kind, target.lstrip("/"))
    return found


def _workbook(archive):
    """Return ({worksheet name: member}, shared strings member or None)."""
    main = dict(_relations(archive, "").values())["officeDocument"]
    relations = _relations(archive, main)
    worksheets = {}
    for sheet in _xml(archive, main).findall("{*}sheets/{*}sheet"):
        # The r:id namespace differs between the two .xlsx variants.
        relation_id = next(value for key, value in sheet.items() if key.endswith("}id"))
        kind, part = relations[relation_id]
        if kind == "worksheet":  # chart sheets are listed here too
            worksheets[sheet.get("name")] = part
    return worksheets, dict(relations.values()).get("sharedStrings")


def _row(row, strings):
    values = {}
    for cell in row.findall("{*}c"):
        reference = re.fullmatch(r"([A-Z]+)[0-9]+", cell.get("r", ""))
        if not reference or reference[1] in values:
            raise WorkbookError("missing, invalid or repeated cell reference")
        values[reference[1]] = _value(cell, strings)
    return {column: value for column, value in values.items() if value}


def _value(cell, strings):
    kind = cell.get("t", "n")
    if kind == "inlineStr":
        inline = cell.find("{*}is")
        return "" if inline is None else _text(inline)
    stored = cell.find("{*}v")
    if stored is None:
        if cell.find("{*}f") is not None:
            raise WorkbookError("formula has no cached value")
        return ""
    value = stored.text or ""
    if kind == "s":
        if not value.isdecimal() or int(value) >= len(strings):
            raise WorkbookError("invalid shared string index")
        return strings[int(value)]
    return _unescape(value) if kind == "str" else value


def _text(node):
    """Join plain and rich text runs, leaving out phonetic guides."""
    parts = node.findall("{*}t") + node.findall("{*}r/{*}t")
    return _unescape("".join(part.text or "" for part in parts))


def _unescape(text):
    """Decode the _xHHHH_ form .xlsx uses for characters XML cannot hold."""
    return re.sub(r"_x([0-9A-Fa-f]{4})_", lambda match: chr(int(match[1], 16)), text)
