from dataclasses import replace
import json
import math
from pathlib import Path

import numpy as np
import pytest

from pt_marl.market import Clearing, Fill, Order, build_orders, clear_orders, settle

FIXTURES = Path(__file__).parent/"fixtures/phase1"


def test_plan_acceptance_fixture():
    fixture = json.loads((FIXTURES/"hand_auction.json").read_text())
    quantities, actions = fixture["quantities_kwh"], fixture["quote_fractions"]
    orders = build_orders(quantities, actions)
    assert [o.price for o in orders] == pytest.approx([.16, .24, .12])
    result = clear_orders(orders, fixture["tie_order"])
    assert len(result.fills) == 1
    fill = result.fills[0]
    expected = fixture["expected"]
    assert (fill.buyer_id, fill.seller_id) == ("B", "A")
    assert (fill.quantity_kwh, fill.price) == pytest.approx([1, .20])
    rows = settle(quantities, result)
    for field, expected_key in [("profit", "profits"), ("grid_only_profit", "grid_only_profits"),
                                 ("benefit", "benefits"), ("grid_import_kwh", "grid_imports_kwh"),
                                 ("grid_export_kwh", "grid_exports_kwh")]:
        assert [getattr(row, field) for row in rows] == pytest.approx(expected[expected_key])
    assert [o.quantity_kwh for o in result.residual_buys] == [1]
    assert [o.quantity_kwh for o in result.residual_sells] == [-1]
    assert all(row.eligible for row in rows)
    assert [row.participated for row in rows] == [True, True, False]


def test_settlement_independently_from_matching():
    # Construct the hand-cleared result directly, so settlement's test does not
    # merely repeat clear_orders() and assume both components are correct.
    result = Clearing((Order("B", .24, 1), Order("C", .12, 1)), (Order("A", .16, -2),),
                      (Fill(1, "B", "A", 1, .20),), (Order("C", .12, 1),), (Order("A", .16, -1),))
    assert [r.profit for r in settle({"A": -2, "B": 1, "C": 1}, result)] == pytest.approx([.3, -.2, -.3])
    with pytest.raises(ValueError, match="physical quantities"):
        settle({"A": -3, "B": 1, "C": 1}, result)
    with pytest.raises(ValueError, match="midpoint"):
        settle({"A": -2, "B": 1, "C": 1}, replace(result, fills=(Fill(1, "B", "A", 1, .21),)))
    with pytest.raises(ValueError):
        settle({"A": -2, "B": 1, "C": 1}, replace(result, fills=(Fill(1, "B", "A", -1, .20),)))


@pytest.mark.parametrize("quantities,actions,volume,profits", [
    ({}, {}, 0, []),
    ({"A": 0, "B": 0}, {"A": 0, "B": 1}, 0, [0, 0]),
    ({"A": 1.5, "B": 2}, {"A": .5, "B": 1}, 0, [-.45, -.6]),
    ({"A": -2, "B": -1}, {"A": .5, "B": 1}, 0, [.2, .1]),
    ({"A": 1, "B": -1}, {"A": .4, "B": .6}, 0, [-.3, .1]),
    ({"A": 1.5, "B": -2}, {"A": .5, "B": .5}, 1.5, [-.3, .35]),
])
def test_edge_cases(quantities, actions, volume, profits):
    result = clear_orders(build_orders(quantities, actions), tuple(quantities))
    assert math.fsum(fill.quantity_kwh for fill in result.fills) == pytest.approx(volume)
    rows = settle(quantities, result)
    assert [row.profit for row in rows] == pytest.approx(profits)
    if not any(q > 0 for q in quantities.values()) or not any(q < 0 for q in quantities.values()):
        assert not any(row.eligible for row in rows)
    assert all(o.quantity_kwh != 0 for o in result.submitted_buys + result.submitted_sells)


def test_multiple_pairwise_prices_and_partial_fills():
    orders = (Order("A", .3, 2), Order("B", .1, -1), Order("C", .2, -2))
    result = clear_orders(orders, ("A", "B", "C"))
    assert [fill.quantity_kwh for fill in result.fills] == [1, 1]
    assert [fill.price for fill in result.fills] == pytest.approx([.2, .25])
    assert result.residual_sells == (Order("C", .2, -1),)
    assert [row.profit for row in settle({"A": 2, "B": -1, "C": -2}, result)] == pytest.approx([-.45, .2, .35])


def test_ties_follow_saved_rank_not_input_order():
    orders = (Order("A", .2, 1), Order("B", .2, 1), Order("C", .2, -1))
    result = clear_orders(orders, ("B", "A", "C"))
    assert result.fills[0].buyer_id == "B"
    assert result == clear_orders(reversed(orders), ("B", "A", "C"))
    assert clear_orders(orders, ("A", "B", "C")).fills[0].buyer_id == "A"
    sellers = (Order("A", .2, -1), Order("B", .2, -1), Order("C", .2, 1))
    assert clear_orders(sellers, ("B", "A", "C")).fills[0].seller_id == "B"


def test_tiny_nonzero_energy_is_not_dropped_and_inputs_are_unchanged():
    quantities, actions = {"A": 1e-12, "B": -1e-12}, {"A": .5, "B": .5}
    original = dict(quantities)
    result = clear_orders(build_orders(quantities, actions), ("A", "B"))
    assert len(result.fills) == 1 and result.fills[0].quantity_kwh == 1e-12
    assert not result.residual_buys and not result.residual_sells
    assert quantities == original
    assert all(row.participated for row in settle(quantities, result))


@pytest.mark.parametrize("action", [-.1, 1.1, float("nan"), float("inf"), True, "0.5", np.array([.5])])
def test_invalid_actions_fail(action):
    with pytest.raises(ValueError):
        build_orders({"A": 1}, {"A": action})


@pytest.mark.parametrize("actions", [{}, {"A": .5, "B": .5}, [0.5]])
def test_missing_or_extra_actions_fail(actions):
    with pytest.raises(ValueError):
        build_orders({"A": 1}, actions)


def test_invalid_orders_ties_and_tariffs_fail():
    with pytest.raises(ValueError):
        Order("A", float("nan"), 1)
    with pytest.raises(ValueError):
        Order("A", .2, float("inf"))
    with pytest.raises(ValueError):
        clear_orders((Order("A", .2, 1), Order("A", .2, -1)), ("A",))
    with pytest.raises(ValueError):
        clear_orders((Order("A", .2, 1),), ("B",))
    with pytest.raises(ValueError):
        clear_orders((), ("A", "A"))
    with pytest.raises(ValueError):
        build_orders({"A": 1}, {"A": .5}, .1, .3)
    with pytest.raises(ValueError):
        settle({"A": 1}, clear_orders((Order("A", .4, 1),), ("A",)))


def test_1000_seeded_clearings_independent_market_invariants():
    rng = np.random.default_rng(314159)
    for _ in range(1000):
        n = int(rng.integers(0, 9))
        ids = tuple(f"agent-{i}" for i in range(n))
        q = {agent: (0.0 if rng.random() < .2 else float(rng.uniform(-5, 5))) for agent in ids}
        actions = {agent: float(rng.choice([0, .25, .5, .75, 1])) if rng.random() < .5 else float(rng.random())
                   for agent in ids}
        ties = tuple(rng.permutation(ids).tolist())
        original = build_orders(q, actions)
        result = clear_orders(original, ties)
        assert result == clear_orders(reversed(original), ties)
        rows = settle(q, result)
        by_id = {order.agent_id: order for order in original}
        volume = math.fsum(fill.quantity_kwh for fill in result.fills)
        assert volume <= min(math.fsum(max(v, 0) for v in q.values()),
                             math.fsum(max(-v, 0) for v in q.values())) + 1e-8
        for fill in result.fills:
            assert fill.quantity_kwh > 0
            bid, ask = by_id[fill.buyer_id].price, by_id[fill.seller_id].price
            assert .1 <= ask <= fill.price <= bid <= .3
            assert fill.price == pytest.approx((bid+ask)/2, abs=1e-12)
        for row in rows:
            assert row.p2p_bought_kwh + row.p2p_sold_kwh <= abs(row.net_quantity_kwh)+1e-8
            assert min(row.grid_import_kwh, row.grid_export_kwh) == 0
            assert row.net_quantity_kwh == pytest.approx(row.p2p_bought_kwh-row.p2p_sold_kwh+row.grid_import_kwh-row.grid_export_kwh, abs=1e-8)
            assert row.profit == pytest.approx(row.p2p_receipts-row.p2p_payments+.1*row.grid_export_kwh-.3*row.grid_import_kwh, abs=1e-8)
            assert row.benefit >= -1e-8
        assert math.fsum(row.p2p_bought_kwh for row in rows) == pytest.approx(volume, abs=1e-8)
        assert math.fsum(row.p2p_sold_kwh for row in rows) == pytest.approx(volume, abs=1e-8)
        assert math.fsum(row.p2p_receipts-row.p2p_payments for row in rows) == pytest.approx(0, abs=1e-8)
        assert math.fsum(row.benefit for row in rows) == pytest.approx(.2*volume, abs=1e-8)
        if result.residual_buys and result.residual_sells:
            assert max(o.price for o in result.residual_buys) < min(o.price for o in result.residual_sells)
