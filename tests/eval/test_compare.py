import pandas as pd
import pytest

from biorag.eval.compare import bootstrap_ci, mcnemar_exact, paired


def test_mcnemar_exact():
    assert mcnemar_exact(4, 7) == pytest.approx(0.548828125)
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(10, 0) == pytest.approx(2 / 1024)
    assert mcnemar_exact(3, 3) == 1.0


def test_bootstrap_ci_brackets_zero_for_identical_and_excludes_it_for_a_shift():
    import numpy as np

    lo, hi = bootstrap_ci(np.zeros(50))
    assert lo == hi == 0.0
    lo, hi = bootstrap_ci(np.r_[np.ones(30), np.zeros(10)])
    assert 0.5 < lo <= 0.75 <= hi < 1.0


def test_paired_counts_fixed_and_broken_on_shared_questions():
    a = pd.DataFrame({"answer_acc": [1, 1, 0, 0, 1], "recall@10": [0.5, 1, 0, 0, 1]},
                     index=["q1", "q2", "q3", "q4", "q5"])
    b = pd.DataFrame({"answer_acc": [1, 0, 1, 1], "recall@10": [1, 1, 0, 1]}, index=["q1", "q2", "q3", "q4"])
    r = paired(a, b, n_boot=200)
    assert r["n"] == 4 and r["correct_a"] == 2 and r["correct_b"] == 3
    assert (r["fixed"], r["broken"]) == (2, 1)
    assert r["fixed_qids"] == ["q3", "q4"] and r["broken_qids"] == ["q2"]
    assert r["recall@10"]["diff"] == pytest.approx((0.5 + 0 + 0 + 1) / 4)
