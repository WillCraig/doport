"""putdocx subset: read-back tests against python-docx.

The supported subset starts a document, adds paragraphs and formatted runs,
creates tables and writes cell contents from scalar expressions with a small
run-format subset (bold/italic/underline), and saves .docx with replace
semantics. Other putdocx forms and all of putpdf remain UNVERIFIED.
"""

import docx
import pytest

from conftest import exec_do
from doport import translate_text


def test_putdocx_begin_paragraph_text_runs_and_read_back(tmp_path):
    _, _, res = exec_do(
        tmp_path,
        "putdocx begin\n"
        "putdocx paragraph\n"
        'putdocx text ("Hello ")\n'
        'putdocx text ("bold"), bold italic underline\n'
        'putdocx text (" plain")\n'
        "putdocx paragraph\n"
        'putdocx text ("n=" + string(3))\n'
        'putdocx save "doc.docx", replace\n',
    )
    assert res.unverified_count == 0
    d = docx.Document(tmp_path / "doc.docx")
    assert [p.text for p in d.paragraphs] == ["Hello bold plain", "n=3"]
    runs = d.paragraphs[0].runs
    assert [r.text for r in runs] == ["Hello ", "bold", " plain"]
    assert not runs[0].bold and not runs[0].italic and not runs[0].underline
    assert runs[1].bold is True
    assert runs[1].italic is True
    assert runs[1].underline is True
    assert not runs[2].bold and not runs[2].italic and not runs[2].underline
    assert len(d.tables) == 0


def test_putdocx_table_cells_and_formatting_read_back(tmp_path):
    _, _, res = exec_do(
        tmp_path,
        "putdocx begin\n"
        "putdocx table results = (2, 2)\n"
        'putdocx table results(1,1) = ("Name"), bold\n'
        'putdocx table results(1,2) = ("Value"), italic underline\n'
        'putdocx table results(2,1) = ("alpha")\n'
        "putdocx table results(2,2) = (2 + 3)\n"
        "putdocx paragraph\n"
        'putdocx text ("after table")\n'
        'putdocx save "table", replace\n',
    )
    assert res.unverified_count == 0
    path = tmp_path / "table.docx"
    assert path.is_file()
    d = docx.Document(path)
    assert len(d.tables) == 1
    t = d.tables[0]
    assert len(t.rows) == 2 and len(t.columns) == 2
    assert t.cell(0, 0).text == "Name"
    assert t.cell(0, 1).text == "Value"
    assert t.cell(1, 0).text == "alpha"
    assert t.cell(1, 1).text == "5"
    h1 = t.cell(0, 0).paragraphs[0].runs[0]
    h2 = t.cell(0, 1).paragraphs[0].runs[0]
    assert h1.bold is True and not h1.italic and not h1.underline
    assert h2.italic is True and h2.underline is True and not h2.bold
    assert [p.text for p in d.paragraphs if p.text] == ["after table"]


def test_putdocx_multiple_tables_and_cell_expression_values(tmp_path):
    _, _, res = exec_do(
        tmp_path,
        "putdocx begin\n"
        "putdocx table a = (1, 2)\n"
        "putdocx table b = (2, 1)\n"
        'putdocx table a(1,1) = ("x")\n'
        'putdocx table a(1,2) = (string(7))\n'
        "putdocx table b(2,1) = (.)\n"
        'putdocx save "multi.docx", replace\n',
    )
    assert res.unverified_count == 0
    d = docx.Document(tmp_path / "multi.docx")
    assert len(d.tables) == 2
    assert d.tables[0].cell(0, 0).text == "x"
    assert d.tables[0].cell(0, 1).text == "7"
    assert d.tables[1].cell(1, 0).text == ""


def test_putdocx_save_replace_existing_and_clear(tmp_path):
    exec_do(
        tmp_path,
        "putdocx begin\n"
        "putdocx paragraph\n"
        'putdocx text ("first")\n'
        'putdocx save "book.docx", replace\n',
    )
    with pytest.raises(FileExistsError, match="already exists"):
        exec_do(
            tmp_path,
            "putdocx begin\n"
            "putdocx paragraph\n"
            'putdocx text ("second")\n'
            'putdocx save "book.docx"\n',
        )
    exec_do(
        tmp_path,
        "putdocx begin\n"
        "putdocx paragraph\n"
        'putdocx text ("old")\n'
        "putdocx clear\n"
        "putdocx begin\n"
        "putdocx paragraph\n"
        'putdocx text ("new")\n'
        'putdocx save "book.docx", replace\n',
    )
    assert [p.text for p in docx.Document(tmp_path / "book.docx").paragraphs] == ["new"]


def test_putdocx_requires_begin_and_paragraph_context(tmp_path):
    with pytest.raises(RuntimeError, match="no document in memory"):
        exec_do(tmp_path, 'putdocx paragraph\n')
    with pytest.raises(RuntimeError, match="no document in memory"):
        exec_do(tmp_path, 'putdocx save "x.docx", replace\n')
    with pytest.raises(RuntimeError, match="no current paragraph"):
        exec_do(
            tmp_path,
            "putdocx begin\n"
            'putdocx text ("x")\n',
        )
    with pytest.raises(ValueError, match="not found"):
        exec_do(
            tmp_path,
            "putdocx begin\n"
            'putdocx table missing(1,1) = ("x")\n',
        )
    with pytest.raises(ValueError, match="outside table"):
        exec_do(
            tmp_path,
            "putdocx begin\n"
            "putdocx table t = (1, 1)\n"
            'putdocx table t(2,1) = ("x")\n',
        )


@pytest.mark.parametrize(
    "line",
    [
        "putdocx begin, landscape",
        "putdocx paragraph, align(center)",
        'putdocx text ("x"), font("Arial")',
        "putdocx text (\"x\") (\"y\")",
        "putdocx text x",
        "putdocx table t = (2, 2), border(all, thin)",
        "putdocx table t = (n, 2)",
        "putdocx table t = (2, 2, 2)",
        "putdocx table t(1,1) = \"x\"",
        'putdocx table t(1,1) = ("x"), color(red)',
        "putdocx table t(0,1) = (\"x\")",
        'putdocx save "x.docx", append',
        'putdocx save "x.pdf", replace',
        'putdocx append "x.docx"',
        "putdocx pagebreak",
        'putdocx using "x.docx"',
        "putdocx clear extra",
    ],
)
def test_putdocx_unsupported_forms_are_unverified(line):
    res = translate_text(line + "\n")
    assert res.unverified_count == 1, line
    assert "# UNVERIFIED" in res.code


def test_putpdf_remains_unsupported():
    res = translate_text("putpdf begin\nputpdf paragraph\nputpdf clear\n")
    assert res.unverified_count == 3
    assert res.code.count("# UNVERIFIED (") == 3
