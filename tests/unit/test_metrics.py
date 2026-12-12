import math

import pytest

from codeqa.eval.metrics import (
    abstention_scores,
    citation_precision,
    citation_recall,
    citation_validity,
    cohen_kappa,
    ndcg_at_k,
    paired_bootstrap,
    percentile,
    recall_at_k,
    reciprocal_rank,
)
from codeqa.spans import Span

A = Span("a.py", 10, 20)
B = Span("b.py", 1, 5)
GOLD = [A, B]


def s(path: str, start: int, end: int) -> Span:
    return Span(path, start, end)


class TestRecall:
    def test_all_hit(self) -> None:
        assert recall_at_k([s("a.py", 15, 30), s("b.py", 5, 9)], GOLD, k=2) == 1.0

    def test_k_cuts_off(self) -> None:
        assert recall_at_k([s("a.py", 15, 30), s("c.py", 1, 2), s("b.py", 1, 1)], GOLD, k=2) == 0.5

    def test_duplicate_hits_on_one_gold_count_once(self) -> None:
        retrieved = [s("a.py", 10, 12), s("a.py", 13, 15), s("a.py", 18, 25)]
        assert recall_at_k(retrieved, GOLD, k=3) == 0.5

    def test_same_file_but_no_line_overlap_misses_at_span_level(self) -> None:
        retrieved = [s("a.py", 21, 40)]
        assert recall_at_k(retrieved, GOLD, k=5, level="span") == 0.0
        assert recall_at_k(retrieved, GOLD, k=5, level="file") == 0.5

    def test_file_level_dedupes_gold_in_same_file(self) -> None:
        gold = [s("a.py", 1, 2), s("a.py", 50, 60)]
        assert recall_at_k([s("a.py", 100, 101)], gold, k=1, level="file") == 1.0

    def test_requires_gold(self) -> None:
        with pytest.raises(ValueError):
            recall_at_k([A], [], k=1)


class TestRankMetrics:
    def test_reciprocal_rank(self) -> None:
        assert reciprocal_rank([s("c.py", 1, 1), s("b.py", 2, 2)], GOLD) == 0.5
        assert reciprocal_rank([s("c.py", 1, 1)], GOLD) == 0.0

    def test_ndcg_perfect(self) -> None:
        assert ndcg_at_k([A, B, s("c.py", 1, 1)], GOLD, k=3) == pytest.approx(1.0)

    def test_ndcg_hand_computed(self) -> None:
        # hits at ranks 2 and 3; ideal has hits at ranks 1 and 2
        retrieved = [s("c.py", 1, 1), A, B]
        dcg = 1 / math.log2(3) + 1 / math.log2(4)
        idcg = 1 / math.log2(2) + 1 / math.log2(3)
        assert ndcg_at_k(retrieved, GOLD, k=3) == pytest.approx(dcg / idcg)

    def test_ndcg_does_not_reward_duplicates(self) -> None:
        assert ndcg_at_k([A, A], [A], k=2) == pytest.approx(1.0)


class TestCitations:
    def test_validity(self) -> None:
        lengths = {"a.py": 100, "b.py": 3}
        cited = [s("a.py", 1, 5), s("b.py", 1, 5), s("ghost.py", 1, 1)]
        assert citation_validity(cited, lengths) == pytest.approx(1 / 3)
        assert citation_validity([], lengths) is None

    def test_precision_and_recall(self) -> None:
        cited = [s("a.py", 19, 22), s("c.py", 1, 3)]
        assert citation_precision(cited, GOLD) == 0.5
        assert citation_recall(cited, GOLD) == 0.5
        assert citation_precision([], GOLD) is None


class TestAbstention:
    def test_scores(self) -> None:
        # questions: 2 unanswerable, 3 answerable
        answerable = [False, False, True, True, True]
        abstained = [True, False, True, False, False]
        sc = abstention_scores(abstained, answerable)
        assert sc.precision == 0.5  # 1 right abstain out of 2 abstains
        assert sc.recall == 0.5  # caught 1 of 2 unanswerable
        assert sc.f1 == 0.5
        assert sc.false_abstain_rate == pytest.approx(1 / 3)

    def test_never_abstaining(self) -> None:
        sc = abstention_scores([False, False], [False, True])
        assert (sc.precision, sc.recall, sc.f1, sc.false_abstain_rate) == (0.0, 0.0, 0.0, 0.0)


def test_cohen_kappa() -> None:
    assert cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    # textbook example: po = 0.7, pe = 0.5*0.6 + 0.5*0.4 = 0.5 -> kappa = 0.4
    a = [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]
    b = [1, 1, 1, 1, 0, 0, 0, 1, 1, 0]
    assert cohen_kappa(a, b) == pytest.approx((0.7 - 0.5) / 0.5)


def test_percentile() -> None:
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile([5], 95) == 5
    assert percentile([1, 2, 3, 4, 5], 100) == 5


class TestPairedBootstrap:
    def test_clear_improvement_is_significant(self) -> None:
        a = [0.0] * 40
        b = [1.0] * 30 + [0.0] * 10
        r = paired_bootstrap(a, b)
        assert r.diff == pytest.approx(0.75)
        assert 0 < r.ci_low < r.diff < r.ci_high <= 1
        assert r.p_value < 0.001

    def test_identical_runs_show_no_difference(self) -> None:
        a = [0.0, 1.0, 0.5, 1.0] * 10
        r = paired_bootstrap(a, list(a))
        assert r.diff == 0 and r.ci_low == 0 and r.ci_high == 0 and r.p_value == 1.0

    def test_noise_is_not_significant(self) -> None:
        a = [1.0, 0.0] * 10
        b = [0.0, 1.0] * 10  # same mean, different questions
        assert paired_bootstrap(a, b).p_value > 0.5

    def test_deterministic_and_validates(self) -> None:
        a, b = [0.0, 1.0, 1.0], [1.0, 1.0, 0.0]
        assert paired_bootstrap(a, b) == paired_bootstrap(a, b)
        with pytest.raises(ValueError):
            paired_bootstrap([1.0], [1.0, 2.0])
