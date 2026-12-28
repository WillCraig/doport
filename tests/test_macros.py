"""Extended macro functions (`local x : fn ...`) on static inputs.

Semantics follow Stata's [P] macro manual: `word count` counts space-separated
tokens with quoted spans grouped, `strlen` is byte length, `subinstr` edits the
source macro in place and supports `all`, `word` and `count()`.
"""

from conftest import sample_df


def test_word_count_and_word_of(run):
    src = (
        'local s "alpha beta  gamma delta"\n'
        "local n : word count `s'\n"
        'display "n=`n\'"\n'
        "local w2 : word 2 of `s'\n"
        'display "w2=`w2\'"\n'
        "local w3 : word 3 `s'\n"
        'display "w3=`w3\'"\n'
        "local w9 : word 9 of `s'\n"
        'display "w9=[`w9\']"\n'
    )
    _, out, res = run(src)
    assert res.unverified_count == 0
    assert "n=4" in out
    assert "w2=beta" in out
    assert "w3=gamma" in out
    assert "w9=[]" in out


def test_word_count_groups_quoted_spans(run):
    src = (
        'local s "a b" c\n'
        "local n : word count `s'\n"
        'display "n=`n\'"\n'
        "local w1 : word 1 of `s'\n"
        "local w2 : word 2 of `s'\n"
        'display "w1=[`w1\'] w2=[`w2\']"\n'
    )
    _, out, res = run(src)
    assert res.unverified_count == 0
    assert "n=2" in out
    assert "w1=[a b] w2=[c]" in out


def test_word_count_of_empty_is_zero(run):
    src = 'local s ""\nlocal n : word count `s\'\ndisplay "n=`n\'"\n'
    _, out, res = run(src)
    assert res.unverified_count == 0
    assert "n=0" in out


def test_strlen_is_bytes_and_ustrlen_characters(run):
    # é is two bytes in UTF-8 but one Unicode character.
    src = (
        'local s "h\u00e9llo"\n'
        "local b : strlen local s\n"
        "local u : ustrlen local s\n"
        "local z : strlen local undefined_name\n"
        'display "b=`b\' u=`u\' z=`z\'"\n'
    )
    _, out, res = run(src)
    assert res.unverified_count == 0
    assert "b=6 u=5 z=0" in out


def test_copy_macro(run):
    src = (
        'local x "abc"\n'
        "local y : copy local x\n"
        "local z : copy local nope\n"
        'display "[`y\'][`z\']"\n'
    )
    _, out, res = run(src)
    assert res.unverified_count == 0
    assert "[abc][]" in out


def test_subinstr_first_occurrence_and_in_place(run):
    src = (
        'local s "a or b or c or d"\n'
        'local t : subinstr local s "or" "and"\n'
        'display "t=`t\' s=`s\'"\n'
    )
    _, out, res = run(src)
    assert res.unverified_count == 0
    assert "t=a and b or c or d s=a and b or c or d" in out


def test_subinstr_all_with_count(run):
    src = (
        'local s "a or b or c or d"\n'
        'local t : subinstr local s "or" "and", all count(local n)\n'
        'display "t=`t\' n=`n\'"\n'
    )
    _, out, res = run(src)
    assert res.unverified_count == 0
    assert "t=a and b and c and d n=3" in out


def test_subinstr_word_option(run):
    src = (
        'local s "sand and candy"\n'
        'local t : subinstr local s "and" "x", all word count(local n)\n'
        'display "t=`t\' n=`n\'"\n'
    )
    _, out, res = run(src)
    assert res.unverified_count == 0
    assert "t=sand x candy n=1" in out


def test_subinstr_global_source(run):
    src = (
        'global g "foo bar"\n'
        'local t : subinstr global g "bar" "baz"\n'
        'display "t=`t\' g=$g"\n'
    )
    _, out, res = run(src)
    assert res.unverified_count == 0
    assert "t=foo baz g=foo baz" in out


def test_dynamic_input_stays_unverified(run):
    # `n' is only known at runtime here, so the extended function cannot be
    # evaluated at translation time and must not be guessed.
    src = (
        'local s "abc def"\n'
        "local n = _N\n"
        "local w : word `n' of `s'\n"
        'display "w=`w\'"\n'
    )
    _, _, res = run(src)
    assert res.unverified_count >= 1


def test_list_uniq_dups_sort(run):
    src = (
        'local A "b a c a b"\n'
        "local u : list uniq A\n"
        "local d : list dups A\n"
        "local s : list sort A\n"
        "local r : list rsort A\n"
        'display "u=`u\' d=`d\' s=`s\' r=`r\'"\n'
    )
    _, out, res = run(src)
    assert res.unverified_count == 0
    assert "u=b a c d=a b s=a a b b c r=c b b a a" in out


def test_list_sizeof_and_posof(run):
    src = (
        'local A "x y z y"\n'
        "local n : list sizeof A\n"
        'local p : list posof "y" in A\n'
        'local q : list posof "nope" in A\n'
        'display "n=`n\' p=`p\' q=`q\'"\n'
    )
    _, out, res = run(src)
    assert res.unverified_count == 0
    assert "n=4 p=2 q=0" in out


def test_list_set_operations(run):
    src = (
        'local A "a b c b"\n'
        'local B "b b d"\n'
        "local u : list A | B\n"
        "local i : list A & B\n"
        "local d : list A - B\n"
        "local e : list A == B\n"
        "local v : list A === B\n"
        "local m : list B in A\n"
        'display "u=`u\' i=`i\' d=`d\' e=`e\' v=`v\' m=`m\'"\n'
    )
    _, out, res = run(src)
    assert res.unverified_count == 0
    assert "u=a b c b d i=b b d=a c e=0 v=0 m=0" in out


def test_list_equality_and_membership(run):
    src = (
        'local A "a b c"\n'
        'local B "b c a"\n'
        'local C "a b"\n'
        "local e : list A == B\n"
        "local v : list A === B\n"
        "local m : list C in A\n"
        "local x : list A in C\n"
        'display "e=`e\' v=`v\' m=`m\' x=`x\'"\n'
    )
    _, out, res = run(src)
    assert res.unverified_count == 0
    assert "e=0 v=1 m=1 x=0" in out


def test_list_retokenize_and_clean(run):
    # clean must adorn the element "y z" minimally: x "y z" has length 7 and
    # two tokens (without quotes it would be length 5 and three tokens).
    src = (
        'local A "  a   b   c  "\n'
        "local r : list retokenize A\n"
        'display "[`r\']"\n'
        'local Q "x" "y z"\n'
        "local c : list clean Q\n"
        "local L : strlen local c\n"
        "local n : word count `c'\n"
        'display "len=`L\' n=`n\'"\n'
    )
    _, out, res = run(src)
    assert res.unverified_count == 0
    assert "[a b c]" in out
    assert "len=7 n=2" in out


def test_list_dynamic_macro_stays_unverified(run):
    src = "local n = _N\nlocal u : list uniq n\n"
    _, _, res = run(src)
    assert res.unverified_count >= 1


def test_compound_quoted_string_with_embedded_quotes(run):
    # `"x "y z" "' is one string "x "y z" " (compound quotes are delimiters,
    # the inner simple quotes are content).
    src = (
        'local Q `"x "y z" "\'\n'
        "local L : strlen local Q\n"
        "local n : word count `Q'\n"
        'display "L=`L\' n=`n\'"\n'
    )
    _, out, res = run(src)
    assert res.unverified_count == 0
    assert "L=8 n=2" in out


def test_matrix_metadata_functions(run):
    # [P] macro: rownames/colnames strip equation prefixes; fullnames keep
    # them; roweq/coleq return one name per row/column with "_" for blank;
    # quoted wraps each name in double quotes.
    src = (
        "mat A = J(2,2,7)\n"
        "mat rown A = r1 eq2:r2\n"
        "mat coln A = eq1:c1 c2\n"
        'local nm "A"\n'
        "local rn : rownames `nm'\n"
        "local cn : colnames `nm'\n"
        "local rf : rowfullnames `nm'\n"
        "local cf : colfullnames `nm'\n"
        "local req : roweq `nm'\n"
        "local ceq : coleq `nm'\n"
        "local nr : rowsof `nm'\n"
        "local nc : colsof `nm'\n"
        "local rq : rownames `nm', quoted\n"
        "local cq : colnames `nm', quoted\n"
        'display "rn=<`rn\'> cn=<`cn\'>"\n'
        'display "rf=<`rf\'> cf=<`cf\'>"\n'
        'display "req=<`req\'> ceq=<`ceq\'>"\n'
        'display "nr=`nr\' nc=`nc\'"\n'
        'display "rq=<`rq\'> cq=<`cq\'>"\n'
    )
    _, out, res = run(src)
    assert res.unverified_count == 0
    assert "rn=<r1 r2> cn=<c1 c2>" in out
    assert "rf=<r1 eq2:r2> cf=<eq1:c1 c2>" in out
    assert "req=<_ eq2> ceq=<eq1 _>" in out
    assert "nr=2 nc=2" in out
    assert 'rq=<"r1" "r2"> cq=<"c1" "c2">' in out


def test_matrix_metadata_from_results(run):
    src = (
        'use "in.dta", clear\n'
        "reg y x\n"
        "local cf : colfullnames e(b)\n"
        "local cn : colnames e(b)\n"
        "local ce : coleq e(b)\n"
        "local rf : rownames e(b)\n"
        "local nr : rowsof e(b)\n"
        "local nc : colsof e(b)\n"
        "local vf : colfullnames e(V)\n"
        "local vn : colnames e(V)\n"
        'display "cf=<`cf\'> cn=<`cn\'> ce=<`ce\'>"\n'
        'display "rf=<`rf\'> nr=`nr\' nc=`nc\'"\n'
        'display "vf=<`vf\'> vn=<`vn\'>"\n'
    )
    _, out, res = run(src, dataframes={"in.dta": sample_df()})
    assert res.unverified_count == 0
    assert "cf=<y:x y:_cons> cn=<x _cons> ce=<y y>" in out
    assert "rf=<y> nr=1 nc=2" in out
    assert "vf=<y:x y:_cons> vn=<x _cons>" in out


def test_matrix_metadata_bad_option_unverified(run):
    src = "mat A = J(2,2,1)\nlocal rn : rownames A, nope\n"
    _, _, res = run(src)
    assert res.unverified_count >= 1


def test_matrix_metadata_dynamic_matrix_unverified(run):
    src = "mat A = J(2,2,1)\nlocal n = _N\nlocal rn : rowsof `n'\n"
    _, _, res = run(src)
    assert res.unverified_count >= 1


def test_piece_wraps_words_at_display_width(run):
    src = (
        'local s "the quick brown fox jumps over the lazy dog"\n'
        'local p1 : piece 1 12 of "`s\'"\n'
        'local p2 : piece 2 12 of "`s\'"\n'
        'local p3 : piece 3 12 of "`s\'"\n'
        'local p4 : piece 4 12 of "`s\'"\n'
        'local p5 : piece 5 12 of "`s\'"\n'
        'display "1=[`p1\'] 2=[`p2\'] 3=[`p3\'] 4=[`p4\'] 5=[`p5\']"\n'
    )
    _, out, res = run(src)
    assert res.unverified_count == 0
    assert "1=[the quick] 2=[brown fox] 3=[jumps over] 4=[the lazy dog] 5=[]" in out


def test_piece_nobreak_keeps_long_word_whole(run):
    src = (
        'local s "alpha supercalifragilistic beta"\n'
        'local p1 : piece 1 10 of "`s\'", nobreak\n'
        'local p2 : piece 2 10 of "`s\'", nobreak\n'
        'local p3 : piece 3 10 of "`s\'", nobreak\n'
        'display "1=[`p1\'] 2=[`p2\'] 3=[`p3\']"\n'
    )
    _, out, res = run(src)
    assert res.unverified_count == 0
    assert "1=[alpha] 2=[supercalifragilistic] 3=[beta]" in out


def test_piece_breaks_long_word_without_nobreak(run):
    src = (
        'local s "abcdefghijk xy"\n'
        'local p1 : piece 1 5 of "`s\'"\n'
        'local p2 : piece 2 5 of "`s\'"\n'
        'local p3 : piece 3 5 of "`s\'"\n'
        'local p4 : piece 4 5 of "`s\'"\n'
        'display "1=[`p1\'] 2=[`p2\'] 3=[`p3\'] 4=[`p4\']"\n'
    )
    _, out, res = run(src)
    assert res.unverified_count == 0
    assert "1=[abcde] 2=[fghij] 3=[k xy] 4=[]" in out


def test_piece_display_columns_wide_chars(run):
    src = (
        'local s "ab 中文字"\n'
        'local p1 : piece 1 6 of "`s\'"\n'
        'local p2 : piece 2 6 of "`s\'"\n'
        'display "1=[`p1\'] 2=[`p2\']"\n'
    )
    _, out, res = run(src)
    assert res.unverified_count == 0
    assert "1=[ab] 2=[中文字]" in out


def test_piece_comma_inside_string_and_macro_expansion(run):
    src = (
        'local lab "hello world"\n'
        'local p : piece 2 7 of "`lab\'"\n'
        'local q : piece 1 5 of "a, b c d"\n'
        'display "p=[`p\'] q=[`q\']"\n'
    )
    _, out, res = run(src)
    assert res.unverified_count == 0
    assert "p=[world] q=[a, b]" in out


def test_piece_dynamic_or_malformed_stays_unverified(run):
    for snippet in (
        "local n = _N\nlocal p : piece 1 `n' of \"abc\"\n",
        'local p : piece 1 5 "abc"\n',
        'local p : piece 1 5 of "abc", unknown\n',
        'local p : piece 0 5 of "abc"\n',
    ):
        _, _, res = run(snippet)
        assert res.unverified_count >= 1, snippet
