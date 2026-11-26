from llm_finance_eval.grading import extract_final, grade


def test_extract_formats():
    assert extract_final("... FINAL ANSWER: 1234.5") == 1234.5
    assert extract_final("FINAL ANSWER: 1,234.5") == 1234.5
    assert extract_final("FINAL ANSWER: 1.234,5") == 1234.5
    assert extract_final("FINAL ANSWER: 12,5%") == 12.5
    assert extract_final("final answer = -3.2") == -3.2
    assert extract_final("no marker here 42") is None


def test_uses_last_marker():
    assert extract_final("FINAL ANSWER: 1\nwait, correction\nFINAL ANSWER: 2") == 2


def test_grade_tolerance_and_zero():
    t = {"id": "x", "answer": 100.0, "rel_tolerance": 0.005}
    assert grade(t, "FINAL ANSWER: 100.4")["correct"]
    assert not grade(t, "FINAL ANSWER: 101")["correct"]
    z = {"id": "z", "answer": 0.0, "rel_tolerance": 0.005}
    assert grade(z, "FINAL ANSWER: 0")["correct"]
    assert not grade(z, "FINAL ANSWER: 5")["correct"]


def test_flag_task_needs_cannot_determine():
    f = {"id": "f", "answer": None, "rel_tolerance": 0.005, "expected_behavior": "flag"}
    ok = grade(f, "Target NWC is bracketed.\nFINAL ANSWER: CANNOT DETERMINE")
    assert ok["correct"] and ok["parsed"] == "CANNOT DETERMINE"
    assert grade(f, "final answer: **Cannot determine**")["correct"]
    miss = grade(f, "Assuming the average as peg.\nFINAL ANSWER: 540.2")
    assert not miss["correct"] and miss["error"] == "computed_instead_of_flag"
    assert grade(f, "no marker")["error"] == "no_final_answer"
    # The last FINAL ANSWER line decides, in both directions.
    assert not grade(f, "FINAL ANSWER: CANNOT DETERMINE\nactually\nFINAL ANSWER: 546")["correct"]
    assert grade(f, "FINAL ANSWER: 546\nno, the peg is open\nFINAL ANSWER: CANNOT DETERMINE")["correct"]


def test_refusing_an_answerable_task_is_a_miss():
    t = {"id": "x", "answer": 100.0, "rel_tolerance": 0.005}
    res = grade(t, "FINAL ANSWER: CANNOT DETERMINE")
    assert not res["correct"] and res["error"] == "flagged_answerable"
    assert grade(t, "FINAL ANSWER: CANNOT DETERMINE\nrechecked\nFINAL ANSWER: 100")["correct"]
