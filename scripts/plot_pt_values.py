"""Plot the frozen illustrative value functions and export worked cash examples."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pt_marl.config import canonical_json, load_config
from pt_marl.preferences import pt_value, reference_cash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/mvp.yaml")
    parser.add_argument("--output", default="runs/phase3/value-functions")
    args = parser.parse_args()
    config = load_config(args.config)
    b = config.behavior
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    x = np.linspace(-.3, .3, 601)
    fig, axis = plt.subplots(figsize=(7, 4.5), layout="constrained")
    for lam in b.heterogeneous_lambdas:
        axis.plot(x, pt_value(x, lam, b.gain_curvature, b.loss_curvature), label=f"PT lambda={lam:g}")
    axis.plot(x, x, "k--", linewidth=1, label="Identity v(x)=x (not native RN cash)")
    axis.axhline(0, color="gray", linewidth=.5)
    axis.axvline(0, color="gray", linewidth=.5)
    axis.set(xlabel="x = (cash - reference cash) / 1 currency unit", ylabel="PT value (utility units)",
             title="Illustrative PT value component: shared gain curve, different losses")
    axis.legend(fontsize=8)
    fig.savefig(output/"pt-values.png", dpi=160)
    plt.close(fig)
    examples = []
    for name, q, cash in [("buyer gain", 1., -.18), ("buyer loss", 1., -.24),
                          ("seller gain", -2., .44), ("seller loss", -2., .36), ("reference", 1., -.20)]:
        reference = float(reference_cash(q, b.reference_price))
        deviation = (cash-reference)/b.money_scale
        examples.append({"case": name, "q_kwh": q, "pi": cash, "R": reference, "x": deviation,
                         "rn_learning_reward": cash,
                         "pt_values": {str(lam): float(pt_value(deviation, lam, b.gain_curvature, b.loss_curvature))
                                       for lam in b.heterogeneous_lambdas}})
    (output/"worked-examples.json").write_bytes(canonical_json({
        "classification": "hand illustrations, not observed market results", "examples": examples}))
    print(output/"pt-values.png")


if __name__ == "__main__":
    main()
