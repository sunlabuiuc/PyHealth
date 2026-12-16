# Contributor: Jiayin Liu (NetID: jiayin6)
# Paper: Diagnosing our datasets: How does my language model learn clinical
#   information? (Jia, Sontag and Agrawal, CHIL 2025)
# Paper link: https://arxiv.org/abs/2505.15024
# Description: Builds the abbreviation inventory used for retrieval (E3) from
#   Wikipedia's "List of medical abbreviations" pages. The inventory never
#   reads MedLingo, so retrieval cannot leak its labels.

"""Build an abbreviation inventory from Wikipedia for MedLingo retrieval (E3).

Wikipedia's "List of medical abbreviations" is split into one page per
letter, each with an ``Abbreviation`` / ``Meaning`` table. A row may list
spelling variants of the abbreviation and several meanings separated by line
breaks or list items; this script writes one ``(abbreviation, sense)`` row per
variant and meaning. Parenthetical notes and reference markers are removed.

The inventory is built without looking at MedLingo, so it is independent of
MedLingo's labels. Its coverage of MedLingo's terms is limited (much clinical
shorthand such as ``bil`` or ``brady`` is not listed), which the example
script reports as retrieval coverage and recall.

Usage (needs internet access; the output is licensed CC BY-SA like Wikipedia)::

    python examples/build_abbreviation_inventory.py --output inventory.csv

The output CSV has the columns ``abbreviation``, ``sense`` and ``source`` and
is read by :meth:`pyhealth.models.clinical_jargon_llm.AbbreviationInventory.from_csv`.
"""

import argparse
import csv
import re
import time
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

PAGE_URL = "https://en.wikipedia.org/wiki/List_of_medical_abbreviations:_{}"
PAGES = ["0–9"] + [chr(code) for code in range(ord("A"), ord("Z") + 1)]
USER_AGENT = "PyHealth-MedLingo-inventory/1.0 (course reproduction)"

_BREAK_TAGS = {"br", "li", "p", "ul", "ol", "dd", "div"}
_SKIP_TAGS = {"sup", "style", "script"}


class WikitableParser(HTMLParser):
    """Collects the cells of every ``wikitable`` on a page.

    Each cell becomes a list of text pieces split at line breaks and list
    items; text inside ``<sup>`` (reference markers) is dropped.

    Examples:
        >>> parser = WikitableParser()
        >>> parser.feed(
        ...     '<table class="wikitable"><tr><th>Abbreviation</th>'
        ...     '<th>Meaning</th></tr><tr><td>PRN<br>prn</td>'
        ...     '<td>as needed<sup>[1]</sup></td></tr></table>'
        ... )
        >>> parser.tables[0][1]
        [['PRN', 'prn'], ['as needed']]
    """

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tables: list[list[list[list[str]]]] = []
        self._table_depth = 0
        self._row: list[list[str]] = []
        self._cell: list[str] = []
        self._piece = ""
        self._in_cell = False
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str]]) -> None:
        if tag == "table":
            classes = (dict(attrs).get("class") or "").split()
            if self._table_depth or "wikitable" in classes:
                self._table_depth += 1
                if self._table_depth == 1:
                    self.tables.append([])
            return
        if not self._table_depth:
            return
        if tag in _SKIP_TAGS:
            self._skip_depth += 1
        elif tag == "tr":
            self._row = []
        elif tag in ("td", "th"):
            self._in_cell, self._cell, self._piece = True, [], ""
        elif tag in _BREAK_TAGS and self._in_cell:
            self._flush_piece()

    def handle_endtag(self, tag: str) -> None:
        if not self._table_depth:
            return
        if tag == "table":
            self._table_depth -= 1
        elif tag in _SKIP_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
        elif tag in ("td", "th") and self._in_cell:
            self._flush_piece()
            self._row.append(self._cell)
            self._in_cell = False
        elif tag == "tr" and self._row:
            self.tables[-1].append(self._row)
            self._row = []
        elif tag in _BREAK_TAGS and self._in_cell:
            self._flush_piece()

    def handle_data(self, data: str) -> None:
        if self._in_cell and not self._skip_depth:
            self._piece += data

    def _flush_piece(self) -> None:
        text = " ".join(self._piece.split())
        if text:
            self._cell.append(text)
        self._piece = ""


def clean_sense(text: str) -> str:
    """Removes parenthetical and bracketed notes from a meaning.

    Args:
        text: A meaning as written on Wikipedia.

    Returns:
        The cleaned meaning.

    Examples:
        >>> clean_sense("as necessary (from Latin pro re nata) [see also]")
        'as necessary'
    """
    previous = None
    while previous != text:
        previous = text
        text = re.sub(r"\([^()]*\)|\[[^\[\]]*\]", "", text)
    return " ".join(text.split()).strip(" ,;:")


def split_variants(text: str) -> list[str]:
    """Splits an abbreviation cell into its spelling variants.

    Variants are separated by commas or the word ``or``. Words separated
    only by spaces are split when they are the same abbreviation in
    different case (``"prn PRN"``); otherwise the spaces are kept, as in
    ``"C & S"``.

    Args:
        text: One line of an abbreviation cell.

    Returns:
        The variants.

    Examples:
        >>> split_variants("prn PRN")
        ['prn', 'PRN']
        >>> split_variants("w/o, wo")
        ['w/o', 'wo']
    """
    variants = []
    for part in re.split(r"\s*,\s*|\s+or\s+", text.strip()):
        words = part.split()
        if len(words) > 1 and len({word.casefold() for word in words}) == 1:
            variants.extend(words)
        elif part:
            variants.append(part)
    return variants


def inventory_rows(html: str, source: str) -> list[tuple[str, str, str]]:
    """Extracts ``(abbreviation, sense, source)`` rows from one page.

    Only tables whose header has ``Abbreviation`` and ``Meaning`` columns are
    used.

    Args:
        html: The page's HTML.
        source: Label written in the ``source`` column.

    Returns:
        One row per abbreviation variant and meaning.

    Examples:
        >>> html = (
        ...     '<table class="wikitable"><tr><th>Abbreviation</th>'
        ...     '<th>Meaning</th></tr><tr><td>HTN</td><td>hypertension'
        ...     '</td></tr></table>'
        ... )
        >>> inventory_rows(html, "wiki")
        [('HTN', 'hypertension', 'wiki')]
    """
    parser = WikitableParser()
    parser.feed(html)
    rows = []
    for table in parser.tables:
        if not table:
            continue
        header = [" ".join(cell).strip().lower() for cell in table[0]]
        if "abbreviation" not in header or "meaning" not in header:
            continue
        abbreviation_index = header.index("abbreviation")
        meaning_index = header.index("meaning")
        for row in table[1:]:
            if len(row) <= max(abbreviation_index, meaning_index):
                continue
            variants = [
                variant
                for piece in row[abbreviation_index]
                for variant in split_variants(piece)
            ]
            senses = [clean_sense(piece) for piece in row[meaning_index]]
            for variant in variants:
                for sense in senses:
                    if sense:
                        rows.append((variant, sense, source))
    return rows


def fetch(url: str) -> str:
    """Downloads a page as text."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=30) as response:
        return response.read().decode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", default="inventory.csv")
    parser.add_argument("--delay", type=float, default=1.0)
    arguments = parser.parse_args()

    rows: list[tuple[str, str, str]] = []
    for page in PAGES:
        url = PAGE_URL.format(urllib.request.quote(page))
        try:
            page_rows = inventory_rows(fetch(url), f"wikipedia:{page}")
        except Exception as error:  # noqa: BLE001 - report and continue
            print(f"skipped {url}: {error}")
            continue
        print(f"{page}: {len(page_rows)} senses")
        rows.extend(page_rows)
        time.sleep(arguments.delay)

    unique = list(dict.fromkeys(rows))
    output = Path(arguments.output)
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["abbreviation", "sense", "source"])
        writer.writerows(unique)
    abbreviations = len({row[0] for row in unique})
    print(f"wrote {len(unique)} senses of {abbreviations} abbreviations to {output}")


if __name__ == "__main__":
    main()
