"""TDB files as they come from other programs and hand editing: Windows or old Mac line endings with expressions
wrapped onto indented lines, a byte-order mark, odd spaces, a Unicode minus; the file is saved back as it was."""
import os
import re

import pytest

from tdb_tweak.engine import Engine, MapRequest
from tdb_tweak.tdbmodel import TDBDocument, pycalphad_text

ROOT = os.path.dirname(os.path.dirname(__file__))
GEN = os.path.join(ROOT, "examples", "Cu-Mg", "Cu-Mg-generated.tdb")
BASE = open(GEN).read()
# expressions continued on an indented line (as Thermo-Calc writes long ones), comments indented, a blank first line
WRAPPED = "\n" + "\n".join((" " + ln) if ln.lstrip().startswith("$") else ln
                           for ln in re.sub(r"(PARAMETER [^\n]*?\) 298\.15)(\s)", r"\1\n     ", BASE).split("\n"))

VARIANTS = {
    "windows": WRAPPED.replace("\n", "\r\n"),
    "old mac": WRAPPED.replace("\n", "\r"),
    "byte-order mark": "﻿" + WRAPPED,
    "odd spaces": WRAPPED.replace("298.15 ", "298.15 ", 3).replace("\nFUNCTION", "\n\fFUNCTION", 1),
    "unicode minus": WRAPPED.replace("-", "−"),
}


def _invariant_T(doc):
    e = Engine()
    e.set_database(doc.compute_text(), list(doc.parameter_values()))
    res = e.run(MapRequest("binary", ("CU", "MG"), tmin=600, tmax=1500, tstep=10, xstep=0.02), doc.parameter_values())
    return sorted(round(float(sum(ys) / len(ys)), 1) for _, _, ys in res.invariants)


@pytest.fixture(scope="module")
def reference():
    return _invariant_T(TDBDocument(BASE))


@pytest.mark.parametrize("name", list(VARIANTS))
def test_variant_reads_like_the_plain_file(name, reference, tmp_path):
    text = VARIANTS[name]
    p = tmp_path / "x.tdb"
    p.write_text(text, encoding="utf-8", newline="")
    doc = TDBDocument.from_file(str(p))
    assert sorted(doc.elements) == ["CU", "MG"] and len(doc.rows) == len(TDBDocument(BASE).rows)
    assert _invariant_T(doc) == pytest.approx(reference, abs=0.2)
    # saved back unchanged where nothing was edited (line endings and byte-order mark included)
    out = tmp_path / "y.tdb"
    doc.save(str(out))
    assert out.read_bytes() == p.read_bytes()


def test_edited_windows_file_keeps_its_line_endings(tmp_path):
    p = tmp_path / "w.tdb"
    p.write_text(VARIANTS["windows"], encoding="utf-8", newline="")
    doc = TDBDocument.from_file(str(p))
    r = next(r for r in doc.rows if r.kind == "VV")
    doc.set_value(r, doc.value(r) + 1000.0)
    doc.save(str(p))
    raw = p.read_bytes()
    assert raw.count(b"\r\n") == raw.count(b"\n") and b"\r\n" in raw


def test_pycalphad_text():
    assert pycalphad_text("﻿A\r\nB\rC D\fE−F​G") == "A\nB\nC D E-FG"


def test_bad_expression_is_named():
    bad = BASE.replace("GHSERCU;", "GHSERCU );", 1)
    doc = TDBDocument(bad)
    msg = doc.bad_expression()
    assert msg is not None and msg.startswith("FUNCTION GFCCCU") and "GHSERCU )" in msg
    assert TDBDocument(BASE).bad_expression() is None
