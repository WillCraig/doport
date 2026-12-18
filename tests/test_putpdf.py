"""putpdf subset: read-back tests against the produced PDF with pypdf.

The supported subset starts a document, adds paragraphs and formatted runs,
creates tables and writes cell contents from scalar expressions with a small
run-format subset (bold/italic/underline), and saves .pdf with replace
semantics. Other putpdf forms remain UNVERIFIED.
"""

import pytest
from pypdf import PdfReader

from conftest import exec_do
from doport import translate_text


def _read_text(path):
    text = " ".join(page.extract_text() or "" for page in PdfReader(str(path)).pages)
    return " ".join(text.split())


def _font_runs(path):
    runs = []

    def visitor(text, cm, tm, font_dict, font_size):
        if text and text.strip():
            base = str(font_dict.get("/BaseFont", "")) if font_dict else ""
            runs.append((text.strip(), base.rsplit("+", 1)[-1].lstrip("/"), font_size))

    for page in PdfReader(str(path)).pages:
        page.extract_text(visitor_text=visitor)
    return runs


def _stroked_lines(path):
    count = 0
    for page in PdfReader(str(path)).pages:
        contents = page.get_contents()
        if contents is None:
            continue
        points = []
        for operands, op in contents.operations:
            if op == b"m":
                points = [tuple(float(x) for x in operands)]
            elif op == b"l" and points:
                points.append(tuple(float(x) for x in operands))
            elif op == b"S" and len(points) >= 2:
                count += 1
                points = []
            elif op in (b"n", b"f", b"B", b"b"):
                points = []
    return count


def _font_for(path, token):
    for text, font, _ in _font_runs(path):
        if token in text:
            return font
    raise AssertionError(f"token {token!r} not found in PDF text runs")


def test_putpdf_begin_paragraph_text_runs_and_read_back(tmp_path):
    _, _, res = exec_do(
        tmp_path,
        "putpdf begin\n"
        "putpdf paragraph\n"
        'putpdf text ("Hello ")\n'
        'putpdf text ("bold "), bold\n'
        'putpdf text ("ital "), italic\n'
        'putpdf text ("both "), bold italic\n'
        'putpdf text ("under"), underline\n'
        'putpdf text (" plain")\n'
        "putpdf paragraph\n"
        'putpdf text ("n=" + string(3))\n'
        'putpdf text (" <tag> & more")\n'
        'putpdf save "doc.pdf", replace\n',
    )
    assert res.unverified_count == 0
    path = tmp_path / "doc.pdf"
    assert path.is_file()
    assert _read_text(path) == "Hello bold ital both under plain n=3 <tag> & more"
    assert _font_for(path, "bold") == "Helvetica-Bold"
    assert _font_for(path, "ital") == "Helvetica-Oblique"
    assert _font_for(path, "both") == "Helvetica-BoldOblique"
    assert _font_for(path, "under") == "Helvetica"
    assert _font_for(path, "Hello") == "Helvetica"
    assert _stroked_lines(path) == 1


def test_putpdf_plain_text_without_underline_has_no_stroke(tmp_path):
    _, _, res = exec_do(
        tmp_path,
        "putpdf begin\n"
        "putpdf paragraph\n"
        'putpdf text ("plain")\n'
        'putpdf save "plain.pdf", replace\n',
    )
    assert res.unverified_count == 0
    assert _stroked_lines(tmp_path / "plain.pdf") == 0


def test_putpdf_table_cells_and_formatting_read_back(tmp_path):
    _, _, res = exec_do(
        tmp_path,
        "putpdf begin\n"
        "putpdf table results = (2, 2)\n"
        'putpdf table results(1,1) = ("Name"), bold\n'
        'putpdf table results(1,2) = ("Value"), italic underline\n'
        'putpdf table results(2,1) = ("alpha")\n'
        "putpdf table results(2,2) = (2 + 3)\n"
        "putpdf paragraph\n"
        'putpdf text ("after table")\n'
        "putpdf save \"table\", replace\n",
    )
    assert res.unverified_count == 0
    path = tmp_path / "table.pdf"
    assert path.is_file()
    assert _read_text(path) == "Name Value alpha 5 after table"
    assert _font_for(path, "Name") == "Helvetica-Bold"
    assert _font_for(path, "Value") == "Helvetica-Oblique"
    # bold header + table grid + underlined header + grid lines
    assert _stroked_lines(path) >= 5


def test_putpdf_multiple_tables_and_cell_expression_values(tmp_path):
    _, _, res = exec_do(
        tmp_path,
        "putpdf begin\n"
        "putpdf table a = (1, 2)\n"
        "putpdf table b = (2, 1)\n"
        'putpdf table a(1,1) = ("x")\n'
        'putpdf table a(1,2) = (string(7))\n'
        'putpdf table b(1,1) = ("bottom")\n'
        "putpdf table b(2,1) = (.)\n"
        'putpdf save "multi.pdf", replace\n',
    )
    assert res.unverified_count == 0
    path = tmp_path / "multi.pdf"
    assert path.is_file()
    assert _read_text(path) == "x 7 bottom"


def test_putpdf_save_replace_existing_and_clear(tmp_path):
    exec_do(
        tmp_path,
        "putpdf begin\n"
        "putpdf paragraph\n"
        'putpdf text ("first")\n'
        'putpdf save "book.pdf", replace\n',
    )
    with pytest.raises(FileExistsError, match="already exists"):
        exec_do(
            tmp_path,
            "putpdf begin\n"
            "putpdf paragraph\n"
            'putpdf text ("second")\n'
            'putpdf save "book.pdf"\n',
        )
    exec_do(
        tmp_path,
        "putpdf begin\n"
        "putpdf paragraph\n"
        'putpdf text ("old")\n'
        "putpdf clear\n"
        "putpdf begin\n"
        "putpdf paragraph\n"
        'putpdf text ("new")\n'
        'putpdf save "book.pdf", replace\n',
    )
    assert _read_text(tmp_path / "book.pdf") == "new"


def test_putpdf_requires_begin_and_paragraph_context(tmp_path):
    with pytest.raises(RuntimeError, match="no document in memory"):
        exec_do(tmp_path, "putpdf paragraph\n")
    with pytest.raises(RuntimeError, match="no document in memory"):
        exec_do(tmp_path, 'putpdf save "x.pdf", replace\n')
    with pytest.raises(RuntimeError, match="no current paragraph"):
        exec_do(
            tmp_path,
            "putpdf begin\n"
            'putpdf text ("x")\n',
        )
    with pytest.raises(RuntimeError, match="no current paragraph"):
        exec_do(
            tmp_path,
            "putpdf begin\n"
            "putpdf table t = (1, 1)\n"
            'putpdf text ("x")\n',
        )
    with pytest.raises(ValueError, match="not found"):
        exec_do(
            tmp_path,
            "putpdf begin\n"
            'putpdf table missing(1,1) = ("x")\n',
        )
    with pytest.raises(ValueError, match="outside table"):
        exec_do(
            tmp_path,
            "putpdf begin\n"
            "putpdf table t = (1, 1)\n"
            'putpdf table t(2,1) = ("x")\n',
        )


@pytest.mark.parametrize(
    "line",
    [
        "putpdf begin, pagesize(legal)",
        "putpdf paragraph, halign(center)",
        'putpdf text ("x"), font("Arial")',
        'putpdf text ("x"), linebreak',
        'putpdf text ("x") ("y")',
        "putpdf text x",
        "putpdf table t = (2, 2), border(all, thin)",
        "putpdf table t = (n, 2)",
        "putpdf table t = (2, 2, 2)",
        "putpdf table t = etable",
        "putpdf table t = matrix(M)",
        'putpdf table t(1,1) = "x"',
        'putpdf table t(1,1) = ("x"), color(red)',
        'putpdf table t(0,1) = ("x")',
        'putpdf save "x.pdf", append',
        'putpdf save "x.pdf", nomsg',
        'putpdf save "x.docx", replace',
        'putpdf append "x.pdf"',
        'putpdf image "foo.png"',
        "putpdf pagebreak",
        "putpdf describe",
        'putpdf using "x.pdf"',
        "putpdf clear extra",
    ],
)
def test_putpdf_unsupported_forms_are_unverified(line):
    res = translate_text(line + "\n")
    assert res.unverified_count == 1, line
    assert "# UNVERIFIED" in res.code
