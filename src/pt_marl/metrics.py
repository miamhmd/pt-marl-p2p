"""Market metrics from saved ledgers; no policy, learning or market mutation."""

import csv
import math
from pathlib import Path

import numpy as np

from pt_marl.preferences import score_outcomes


def mean_defined(values):
    values = [float(v) for v in values if v is not None]
    return math.fsum(values)/len(values) if values else None


def ratio(numerator, denominator):
    return numerator/denominator if denominator > 0 else None


def close(actual, expected):
    if not math.isfinite(actual) or not math.isclose(actual, expected, rel_tol=0, abs_tol=1e-8):
        raise ValueError(f"Ledger/metric inconsistency: {actual} != {expected}")


def scenario_metrics(trace, config, reward_spec):
    """Six-period episode totals and period diagnostics, derived from actual fills."""
    ids, market = config.agent_ids, config.market
    if not trace["terminated"] or len(trace["periods"]) != config.periods:
        raise ValueError("Metrics require a complete episode")
    periods, cash_rows, q_rows = [], [], []
    individual = {a: {"profit": 0., "benefit": 0., "eligible_periods": 0, "participating_periods": 0,
                      "eligible_energy_kwh": 0., "cleared_energy_kwh": 0.} for a in ids}
    total_price_cash = 0.
    for t, period in enumerate(trace["periods"], 1):
        if period["period"] != t:
            raise ValueError("Invalid period order")
        decisions = {r["agent_id"]: r for r in period["decisions"]}
        settlements = {r["agent_id"]: r for r in period["settlements"]}
        if set(decisions) != set(ids) or set(settlements) != set(ids):
            raise ValueError("Missing/duplicate agent ledger")
        q = {a: decisions[a]["net_quantity_kwh"] for a in ids}
        bought, sold, paid, received = ({a: 0. for a in ids} for _ in range(4))
        fills = period["clearing"]["fills"]
        for fill in fills:
            buyer, seller, v, p = (fill[k] for k in ("buyer_id", "seller_id", "quantity_kwh", "price"))
            if buyer not in ids or seller not in ids or not q[buyer] > 0 or not q[seller] < 0 or not v > 0:
                raise ValueError("Invalid fill")
            if not market.grid_sell <= p <= market.grid_buy:
                raise ValueError("Clearing price outside tariffs")
            close(p, (decisions[buyer]["quote_price"]+decisions[seller]["quote_price"])/2)
            bought[buyer] += v; sold[seller] += v
            paid[buyer] += v*p; received[seller] += v*p
        volume = math.fsum(f["quantity_kwh"] for f in fills)
        notional = math.fsum(f["quantity_kwh"]*f["price"] for f in fills)
        vwap = ratio(notional, volume)
        sd = math.sqrt(math.fsum(f["quantity_kwh"]*(f["price"]-vwap)**2 for f in fills)/volume) if volume else None
        possible = min(math.fsum(max(v, 0) for v in q.values()), math.fsum(max(-v, 0) for v in q.values()))
        cash = []
        for a in ids:
            d, s = decisions[a], settlements[a]
            close(q[a], d["demand_kwh"]-d["pv_kwh"])
            close(d["quote_price"], market.grid_sell+d["quote_fraction"]*(market.grid_buy-market.grid_sell))
            imports, exports = max(q[a], 0)-bought[a], max(-q[a], 0)-sold[a]
            if imports < -1e-8 or exports < -1e-8:
                raise ValueError("Overfilled physical quantity")
            pi = received[a]-paid[a]+market.grid_sell*exports-market.grid_buy*imports
            grid = market.grid_sell*max(-q[a], 0)-market.grid_buy*max(q[a], 0)
            benefit = pi-grid
            eligible = q[a] != 0 and any(q[a]*other < 0 for other in q.values())
            participated = bought[a]+sold[a] > 0
            for key, value in {"profit": pi, "grid_only_profit": grid, "benefit": benefit,
                               "p2p_bought_kwh": bought[a], "p2p_sold_kwh": sold[a],
                               "p2p_payments": paid[a], "p2p_receipts": received[a],
                               "grid_import_kwh": imports, "grid_export_kwh": exports}.items():
                close(s[key], value)
            if s["eligible"] != eligible or s["participated"] != participated or benefit < -1e-8:
                raise ValueError("Invalid benefit/participation ledger")
            row = individual[a]
            row["profit"] += pi; row["benefit"] += benefit
            row["eligible_periods"] += int(eligible); row["participating_periods"] += int(participated)
            row["eligible_energy_kwh"] += abs(q[a]) if eligible else 0.
            row["cleared_energy_kwh"] += bought[a]+sold[a]
            cash.append(pi)
        close(period["p2p_kwh"], volume)
        close(period["total_profit"], math.fsum(cash))
        close(period["total_benefit"], (market.grid_buy-market.grid_sell)*volume)
        periods.append({"period": t, "pairwise_prices": [f["price"] for f in fills],
                        "p2p_kwh": volume, "feasible_kwh": possible, "cleared_fraction": ratio(volume, possible),
                        "price_vwap": vwap, "price_sd": sd})
        total_price_cash += notional
        cash_rows.append(cash); q_rows.append([q[a] for a in ids])
    for row in individual.values():
        row["participation_rate"] = ratio(row["participating_periods"], row["eligible_periods"])
        row["cleared_energy_fraction"] = ratio(row["cleared_energy_kwh"], row["eligible_energy_kwh"])
    volume = math.fsum(p["p2p_kwh"] for p in periods)
    welfare = math.fsum(v["benefit"] for v in individual.values())
    close(welfare, (market.grid_buy-market.grid_sell)*volume)
    return {"scenario_id": trace["scenario_id"], "periods": periods, "individual": individual,
            "p2p_kwh": volume, "benefit": welfare,
            "total_profit": math.fsum(r["profit"] for r in individual.values()),
            "price_vwap": ratio(total_price_cash, volume),
            "mean_within_period_price_sd": mean_defined(p["price_sd"] for p in periods),
            "mean_period_cleared_fraction": mean_defined(p["cleared_fraction"] for p in periods),
            "participation_rate": ratio(sum(r["participating_periods"] for r in individual.values()),
                                         sum(r["eligible_periods"] for r in individual.values())),
            "min_benefit": min(r["benefit"] for r in individual.values()),
            "benefit_range": max(r["benefit"] for r in individual.values())-min(r["benefit"] for r in individual.values()),
            **score_outcomes(config, np.asarray(cash_rows), np.asarray(q_rows), reward_spec)}


def metric_vector(scenario):
    """Comparable scalars only: native utilities are intentionally excluded."""
    result = {k: scenario[k] for k in ("p2p_kwh", "benefit", "total_profit", "price_vwap",
              "mean_within_period_price_sd", "mean_period_cleared_fraction", "participation_rate",
              "min_benefit", "benefit_range")}
    for a, row in scenario["individual"].items():
        for key in ("profit", "benefit", "participation_rate", "cleared_energy_fraction"):
            result[f"{key}_{a}"] = row[key]
    for profile, values in scenario["common_pt_utility"].items():
        result[f"utility_{profile}"] = values["total"]
        result.update({f"utility_{profile}_{a}": v for a, v in values["by_agent"].items()})
    return result


def aggregate_scenarios(scenarios):
    vectors = [metric_vector(s) for s in scenarios]
    if not vectors:
        raise ValueError("Cannot summarize an empty evaluation split")
    return {"means": {key: mean_defined(v[key] for v in vectors) for key in vectors[0]},
            "defined_scenarios": {key: sum(v[key] is not None for v in vectors) for key in vectors[0]}}


def audit_csv(directory, expected, config):
    """Independent arithmetic from CSV agent/fill rows, not JSON metric functions."""
    directory = Path(directory)
    with (directory/"agents.csv").open(newline="") as handle:
        agents = list(csv.DictReader(handle))
    with (directory/"fills.csv").open(newline="") as handle:
        fills = list(csv.DictReader(handle))
    ids, gb, gs = config.agent_ids, config.market.grid_buy, config.market.grid_sell
    if len(agents) != config.periods*3 or len({(r["period"], r["agent_id"]) for r in agents}) != len(agents):
        raise ValueError("CSV has missing/duplicate agent-periods")
    benefits, profits, eligible, participating, energy, cleared = ({a: [] for a in ids} for _ in range(6))
    prices, dispersions, fractions, vs = [], [], [], []
    utility = {p: {a: [] for a in ids} for p in ("hom", "het")}
    for t in range(1, config.periods+1):
        rows = [r for r in agents if int(r["period"]) == t]
        trades = [r for r in fills if int(r["period"]) == t]
        volume = sum(float(r["quantity_kwh"]) for r in trades)
        price = sum(float(r["quantity_kwh"])*float(r["price"]) for r in trades)/volume if volume else None
        dispersion = (sum(float(r["quantity_kwh"])*(float(r["price"])-price)**2 for r in trades)/volume)**.5 if volume else None
        qs = {r["agent_id"]: float(r["demand_kwh"])-float(r["pv_kwh"]) for r in rows}
        possible = min(sum(q for q in qs.values() if q > 0), sum(-q for q in qs.values() if q < 0))
        prices.append((price, volume)); dispersions.append(dispersion)
        fractions.append(volume/possible if possible > 0 else None); vs.append(volume)
        for r in rows:
            a, q = r["agent_id"], qs[r["agent_id"]]
            buys = [f for f in trades if f["buyer_id"] == a]; sells = [f for f in trades if f["seller_id"] == a]
            bought = sum(float(f["quantity_kwh"]) for f in buys); sold = sum(float(f["quantity_kwh"]) for f in sells)
            pi = (sum(float(f["quantity_kwh"])*float(f["price"]) for f in sells)
                  -sum(float(f["quantity_kwh"])*float(f["price"]) for f in buys)
                  +gs*(max(-q, 0)-sold)-gb*(max(q, 0)-bought))
            benefit = pi-(gs*max(-q, 0)-gb*max(q, 0))
            close(float(r["profit"]), pi); close(float(r["benefit"]), benefit)
            benefits[a].append(benefit); profits[a].append(pi)
            is_eligible = q != 0 and any(q*other < 0 for other in qs.values())
            eligible[a].append(int(is_eligible)); participating[a].append(int(bought+sold > 0))
            energy[a].append(abs(q) if is_eligible else 0.); cleared[a].append(bought+sold)
            x = (pi+config.behavior.reference_price*q)/config.behavior.money_scale
            for profile, lam in (("hom", config.behavior.homogeneous_lambdas), ("het", config.behavior.heterogeneous_lambdas)):
                # Deliberately scalar math, independent of preferences.pt_value/score_outcomes.
                u = x**config.behavior.gain_curvature if x >= 0 else -lam[ids.index(a)]*(-x)**config.behavior.loss_curvature
                utility[profile][a].append(u)
        ep = expected["periods"][t-1]
        for key, actual in (("p2p_kwh", volume), ("price_vwap", price), ("price_sd", dispersion),
                            ("cleared_fraction", fractions[-1])):
            if actual is None:
                if ep[key] is not None:
                    raise ValueError("Undefined CSV metric differs")
            else:
                close(ep[key], actual)
    v = sum(vs)
    actual = {"p2p_kwh": v, "benefit": sum(map(sum, benefits.values())), "total_profit": sum(map(sum, profits.values())),
              "price_vwap": sum(p*w for p, w in prices if p is not None)/v if v else None,
              "mean_within_period_price_sd": mean_defined(dispersions), "mean_period_cleared_fraction": mean_defined(fractions),
              "participation_rate": ratio(sum(map(sum, participating.values())), sum(map(sum, eligible.values()))),
              "min_benefit": min(map(sum, benefits.values())), "benefit_range": max(map(sum, benefits.values()))-min(map(sum, benefits.values()))}
    for a in ids:
        actual.update({f"profit_{a}": sum(profits[a]), f"benefit_{a}": sum(benefits[a]),
                       f"participation_rate_{a}": ratio(sum(participating[a]), sum(eligible[a])),
                       f"cleared_energy_fraction_{a}": ratio(sum(cleared[a]), sum(energy[a]))})
    for profile in utility:
        actual[f"utility_{profile}"] = sum(map(sum, utility[profile].values()))
        actual.update({f"utility_{profile}_{a}": sum(utility[profile][a]) for a in ids})
    close(actual["benefit"], (gb-gs)*v)
    for key, value in metric_vector(expected).items():
        if value is None or actual[key] is None:
            if value != actual[key]:
                raise ValueError(f"Undefined metric mismatch: {key}")
        else:
            close(value, actual[key])
    return True
