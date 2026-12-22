"""Check the holdout coverage and reconstruct the reported errors from predictions."""

from pathlib import Path
import numpy as np
import pandas as pd


def verify(work):
    folder = work / "cycles"
    keys = ["held_out", "input", "method"]
    predictions = pd.read_csv(folder / "predictions.csv")
    reference = pd.read_csv(
        Path(__file__).parent / "results/cycles_scores.csv"
    ).set_index(keys)
    assert not predictions.duplicated(keys + ["roast", "dilution"]).any()
    assert predictions.groupby(keys).size().eq(30).all()
    for target in ["tds", "agtron"]:
        errors = (predictions[target] - predictions["pred_" + target]).abs()
        measured = predictions.assign(error=errors).groupby(keys).error.mean()
        assert measured.index.equals(reference.sort_index().index)
        np.testing.assert_allclose(
            measured, reference.sort_index()[target + "_mae"], atol=1e-6
        )
    print(
        "Verified all 30 predictions per setting and the mean errors against results/cycles_scores.csv."
    )
    print(
        reference.loc["roast"]
        .loc[
            ["charge", "outbound", "1", "5", "choose_full", "choose_with_half"],
            ["tds_mae", "agtron_mae"],
        ]
        .round(5)
    )
    print("Charge vs strength for each roast")
    print(pd.read_csv(folder / "calibration.csv").round(4).to_string(index=False))


if __name__ == "__main__":
    verify(Path(__file__).parent / "work")
