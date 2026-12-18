"""putexcel subset: read-back tests against openpyxl.

The supported subset writes .xlsx cells/ranges from scalar Stata expressions,
applies a small formatting subset, and leaves the rest of putexcel (matrices,
formulas, returned results, images, etable, borders/fills, dates, ...) as
UNVERIFIED. putpdf is intentionally unsupported; see tests/test_putdocx.py
for the putdocx subset.
"""

import openpyxl
import pytest

from conftest import exec_do
from doport import translate_text


def test_putexcel_set_write_and_read_back(tmp_path):
    ns, out, res = exec_do(
        tmp_path,
        'putexcel set "out.xlsx", replace\n'
        'putexcel A1 = "Name" B1 = "Value"\n'
        'putexcel A2 = "alpha" B2 = 1.5\n'
        "putexcel C1 = 2 + 3 * 4\n",
    )
    assert res.unverified_count == 0
    wb = openpyxl.load_workbook(tmp_path / "out.xlsx")
    ws = wb["Sheet1"]
    assert wb.sheetnames == ["Sheet1"]
    assert ws["A1"].value == "Name"
    assert ws["B1"].value == "Value"
    assert ws["A2"].value == "alpha"
    assert ws["B2"].value == 1.5
    assert ws["C1"].value == 14


def test_putexcel_default_extension_and_expressions(tmp_path):
    exec_do(
        tmp_path,
        'putexcel set results, replace\n'
        "putexcel A1 = sqrt(16)\n"
        'putexcel A2 = lower("ABC")\n'
        'putexcel A3 = "n=" + string(3)\n',
    )
    path = tmp_path / "results.xlsx"
    assert path.is_file()
    ws = openpyxl.load_workbook(path).active
    assert ws["A1"].value == 4
    assert ws["A2"].value == "abc"
    assert ws["A3"].value == "n=3"


def test_putexcel_modify_preserves_sheets_and_cells(tmp_path):
    exec_do(
        tmp_path,
        'putexcel set "book.xlsx", replace\n'
        'putexcel A1 = "first"\n'
        'putexcel set "book.xlsx", modify sheet("Results")\n'
        'putexcel A1 = "second"\n'
        'putexcel set "book.xlsx", modify\n'
        "putexcel B2 = 7\n",
    )
    wb = openpyxl.load_workbook(tmp_path / "book.xlsx")
    assert wb.sheetnames == ["Sheet1", "Results"]
    assert wb["Sheet1"]["A1"].value == "first"
    assert wb["Sheet1"]["B2"].value == 7
    assert wb["Results"]["A1"].value == "second"


def test_putexcel_sheet_replace_clears_sheet(tmp_path):
    exec_do(
        tmp_path,
        'putexcel set "book.xlsx", replace\n'
        'putexcel A1 = "old"\n'
        'putexcel set "book.xlsx", modify sheet("Sheet1", replace)\n'
        'putexcel B1 = "new"\n',
    )
    ws = openpyxl.load_workbook(tmp_path / "book.xlsx")["Sheet1"]
    assert ws["A1"].value is None
    assert ws["B1"].value == "new"


def test_putexcel_existing_file_requires_modify_or_replace(tmp_path):
    exec_do(
        tmp_path,
        'putexcel set "book.xlsx", replace\n'
        'putexcel A1 = "ok"\n',
    )
    with pytest.raises(FileExistsError, match="already exists"):
        exec_do(tmp_path, 'putexcel set "book.xlsx"\nputexcel A1 = "no"\n')


def test_putexcel_ranges_merge_and_formats(tmp_path):
    exec_do(
        tmp_path,
        'putexcel set "styled.xlsx", replace\n'
        'putexcel A1:C1 = "Title", merge bold hcenter underline\n'
        "putexcel A2:B2 = 7, italic right vcenter txtwrap\n"
        "putexcel A3 = 3.14159, nformat(number_d2)\n"
        "putexcel A4 = 0.25, nformat(percent_d2)\n"
        "putexcel B3 = 1000, nformat(number_sep)\n"
        'putexcel A5 = "fine", nformat("0.000")\n'
        "putexcel A6:B6, strikeout bottom left\n",
    )
    wb = openpyxl.load_workbook(tmp_path / "styled.xlsx")
    ws = wb["Sheet1"]
    assert {str(r) for r in ws.merged_cells.ranges} == {"A1:C1"}
    assert ws["A1"].value == "Title"
    assert ws["A1"].font.bold is True
    assert ws["A1"].font.underline == "single"
    assert ws["A1"].alignment.horizontal == "center"
    assert ws["A2"].value == 7
    assert ws["B2"].value == 7
    assert ws["A2"].font.italic is True
    assert ws["A2"].alignment.horizontal == "right"
    assert ws["A2"].alignment.vertical == "center"
    assert ws["A2"].alignment.wrap_text is True
    assert ws["A3"].value == pytest.approx(3.14159)
    assert ws["A3"].number_format == "0.00"
    assert ws["A4"].number_format == "0.00%"
    assert ws["B3"].number_format == "#,##0"
    assert ws["A5"].number_format == "0.000"
    for ref in ("A6", "B6"):
        assert ws[ref].font.strike is True
        assert ws[ref].alignment.vertical == "bottom"
        assert ws[ref].alignment.horizontal == "left"


def test_putexcel_missing_and_formula_like_string(tmp_path):
    exec_do(
        tmp_path,
        'putexcel set "edge.xlsx", replace\n'
        'putexcel A1 = "=SUM(B1:B2)" B1 = 1 B2 = 2\n'
        "putexcel A2 = .\n",
    )
    ws = openpyxl.load_workbook(tmp_path / "edge.xlsx").active
    assert ws["A1"].value == "=SUM(B1:B2)"
    assert ws["A1"].data_type == "s"
    assert ws["B1"].value == 1
    assert ws["B2"].value == 2
    assert ws["A2"].value is None


def test_putexcel_requires_set_before_write(tmp_path):
    with pytest.raises(RuntimeError, match="no workbook set"):
        exec_do(tmp_path, 'putexcel A1 = "x"\n')


@pytest.mark.parametrize(
    "line",
    [
        'putexcel A1 = matrix(M)',
        'putexcel A1 = formula("SUM(B1:B2)")',
        "putexcel A1 = etable",
        "putexcel A1 = rscalars",
        'putexcel A1 = image("foo.png")',
        "putexcel A1 = 5, asdate",
        "putexcel A1 = 5, border(all, thin)",
        "putexcel A1:B2, bold overwritefmt",
        "putexcel A1 = 5, merge",
        "putexcel A1, neversupported",
    ],
)
def test_putexcel_unsupported_forms_are_unverified(line):
    src = 'putexcel set "x.xlsx", replace\n' + line + "\n"
    res = translate_text(src)
    assert res.unverified_count == 1
    assert "# UNVERIFIED" in res.code


def test_putexcel_set_unsupported_forms_are_unverified():
    for line in (
        'putexcel set "x.xls", replace',
        'putexcel set "x.xlsx", open',
        'putexcel set "x.xlsx", modify replace',
        'putexcel set "x.xlsx", replace sheet("S", replace nogrid)',
        'putexcel using "x.xlsx", replace',
        'putexcel save',
        'putexcel describe',
        'putexcel clear',
    ):
        res = translate_text(line + "\n")
        assert res.unverified_count == 1, line


def test_putpdf_remains_unsupported():
    res = translate_text("putpdf clear\n")
    assert res.unverified_count == 1
    assert res.code.count("# UNVERIFIED (") == 1
