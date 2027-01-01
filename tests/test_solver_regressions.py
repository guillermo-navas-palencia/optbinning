"""Check monotone partitions with tight size and class bounds."""

import numpy as np
import pytest

from optbinning.binning.cp import BinningCP
from optbinning.binning.mip import BinningMIP


def _solve(solver, trend, ne, e, w_ne, w_e, turn=None):
    args = (trend, 1, 4, 10, 100, 3, 60, 3, 60, 0,
            None, "consecutive", 0, None)
    model = (BinningCP(*args, 5) if solver == "cp" else
             BinningMIP(*args, "cbc", 5))
    model.build_model("iv", ne, e, w_ne, w_e, turn)
    status, cuts = model.solve()
    return status, tuple(np.flatnonzero(cuts) + 1), model


@pytest.mark.parametrize("solver", ["cp", "mip"])
@pytest.mark.parametrize("trend,turn,expected", [
    ("peak_heuristic", 0, (2, 7)),
    ("valley_heuristic", 6, (1, 2, 7)),
])
def test_monotonic_heuristic(solver, trend, turn, expected):
    ne = np.array([3, 11, 16, 4, 10, 3, 6])
    e = np.array([18, 4, 16, 6, 17, 15, 1])
    status, ends, _ = _solve(solver, trend, ne, e, ne, e, turn)
    assert status == "OPTIMAL"
    assert ends == expected


def _feasible_partitions(ne, e, w_ne, w_e, trend, scaled):
    feasible = {}
    for mask in range(1 << (len(e) - 1)):
        ends = [i + 1 for i in range(len(e) - 1) if mask & (1 << i)]
        ends.append(len(e))
        if len(ends) > 4:
            continue

        start = 0
        objective = 0
        rates = []
        for end in ends:
            a, b = ne[start:end].sum(), e[start:end].sum()
            if not (3 <= a <= 60 and 3 <= b <= 60 and 10 <= a + b <= 100):
                break

            wa, wb = w_ne[start:end].sum(), w_e[start:end].sum()
            p, q = wb / w_e.sum(), wa / w_ne.sum()
            iv = (p - q) * np.log(p / q)
            rate = wb / (wa + wb)
            rates.append(int(1e6 * rate) if scaled else rate)
            objective += int(1e6 * iv) if scaled else iv
            start = end
        else:
            if trend == "ascending":
                valid = np.all(np.diff(rates) >= 0)
            else:
                valid = np.all(np.diff(rates) <= 0)
            if valid:
                feasible[tuple(ends)] = objective
    return feasible


@pytest.mark.parametrize("solver", ["cp", "mip"])
@pytest.mark.parametrize("trend", ["ascending", "descending"])
@pytest.mark.parametrize("case", [
    "tight", "suboptimal", "weighted", "ties", 0, 1, 2, 3])
def test_monotonic_optimum(solver, trend, case):
    ne = np.array([3, 11, 16, 4, 10, 3, 6])
    e = np.array([18, 4, 16, 6, 17, 15, 1])
    if case == "suboptimal":
        ne = np.array([15, 19, 18, 11])
        e = np.array([19, 20, 20, 2])
    elif case == "ties":
        ne = e = np.full(5, 5)
    elif isinstance(case, int):
        ne, e = np.random.default_rng(case).integers(1, 20, size=(2, 5))
    if trend == "ascending" and case in ("tight", "suboptimal", "weighted"):
        ne, e = ne[::-1], e[::-1]
    w_ne, w_e = ne, e
    if case == "weighted":
        # Raw counts set support, weighted masses set rates and IV.
        w_ne, w_e = ne / 4, e / 2
        ne = e = np.full(7, 10)

    feasible = _feasible_partitions(ne, e, w_ne, w_e, trend, solver == "cp")
    if case == "tight":
        expected = (5, 7) if trend == "ascending" else (2, 7)
        assert list(feasible) == [expected]

    status, selected, model = _solve(solver, trend, ne, e, w_ne, w_e)
    if not feasible:
        assert status == "INFEASIBLE"
        return
    assert status == "OPTIMAL"
    assert selected in feasible
    optimum = max(feasible.values())
    if solver == "cp":
        assert feasible[selected] == optimum
        assert model.solver_.objective_value == pytest.approx(
            optimum, rel=0, abs=1e-7)
    else:
        assert feasible[selected] == pytest.approx(optimum, rel=1e-8, abs=1e-9)
