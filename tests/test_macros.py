"""Extended macro functions (`local x : fn ...`) on static inputs.

Semantics follow Stata's [P] macro manual: `word count` counts space-separated
tokens with quoted spans grouped, `strlen` is byte length, `subinstr` edits the
source macro in place and supports `all`, `word` and `count()`.
"""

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
