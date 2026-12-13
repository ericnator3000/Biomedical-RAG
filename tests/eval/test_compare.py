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


def test_compare_pools_repeats_with_sign_test(monkeypatch):
    import pandas as pd

    from biorag.eval import compare as cmp

    acc = {("A", "r1"): [0, 0, 1, 0], ("A", "r2"): [0, 1, 1, 0],
           ("B", "r1"): [1, 1, 1, 0], ("B", "r2"): [1, 0, 1, 1]}
    monkeypatch.setattr(cmp, "_load", lambda exp, d, suffix=None: pd.DataFrame(
        {"answer_acc": acc[(exp, d)]}, index=["q1", "q2", "q3", "q4"]))
    res = cmp.compare("A", "B", "r1", reps=["r2"], n_boot=200)
    assert res["reps"] == 2 and res["n"] == 4
    assert res["acc_per_rep"] == {"a": [0.25, 0.5], "b": [0.75, 0.75]}
    assert (res["b_higher"], res["a_higher"]) == (2, 0)   # q1 1.0 vs 0, q4 0.5 vs 0; q2 tie, q3 tie
    assert res["sign_test_p"] == cmp.mcnemar_exact(2, 0)
    assert abs(res["answer_acc"]["diff"] - 0.375) < 1e-9
    assert "mcnemar_p" not in res


def test_main_prints_pooled_repeats(monkeypatch, tmp_path, capsys):
    from biorag.eval import compare as cmp

    monkeypatch.setattr(cmp, "compare", lambda *a, **k: {
        "a": "A", "b": "B", "n": 4, "reps": 2, "b_higher": 2, "a_higher": 0, "sign_test_p": 0.5,
        "acc_per_rep": {"a": [0.25, 0.5], "b": [0.75, 0.75]},
        "answer_acc": {"a": 0.375, "b": 0.75, "diff": 0.375, "ci95": [0.1, 0.6]}})
    cmp.main(["A", "B", "--reps", "r2", "--out", str(tmp_path)])
    assert "sign test p=0.5000" in capsys.readouterr().out
    assert (tmp_path / "compare_A_vs_B_reps.json").exists()
