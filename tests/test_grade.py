import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from grade import grade_mc, grade_number, grade_math  # noqa: E402


def test_mc_reads_the_answer_line():
    assert grade_mc("Some reasoning...\nANSWER: C", "C") == (True, "C")
    assert grade_mc("ANSWER: (B)", "B")[0]
    assert grade_mc("**ANSWER: D**", "D")[0]


def test_mc_refusing_all_options_is_wrong():
    # seen in SuperGPQA: the model says none of the options is correct
    assert grade_mc("ANSWER: None of the above", "E") == (False, None)


def test_number_ignores_formatting():
    assert grade_number("ANSWER: 1,250", "1250")[0]
    assert grade_number("ANSWER: $4.00", "4")[0]
    assert grade_number("ANSWER: 3/4", "0.75")[0]


def test_missing_answer_line_is_wrong():
    assert grade_number("I think it is 5", "5") == (False, None)
    assert grade_math("the answer is 7", "7") == (False, None)


def test_math_equivalent_forms():
    assert grade_math(r"ANSWER: \dfrac{1}{2}", r"\frac{1}{2}")[0]
    assert grade_math("ANSWER: 0.5", r"\frac{1}{2}")[0]
    assert grade_math(r"ANSWER: 2\sqrt{3}", r"\sqrt{12}")[0]
    assert not grade_math("ANSWER: 7", "8")[0]
