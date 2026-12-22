import csv, numpy as np


def rows(f):
    return list(csv.DictReader(open(f + ".csv")))


a = rows("predictions")
s = rows("scores")
for method in ["ridge", "pls", "joint_selection"]:
    for key in [
        "charge",
        "outbound",
        "1",
        "2",
        "5",
        "charge_poly",
        "all_outbound",
        "outbound_trim",
    ]:
        p = [
            r
            for r in a
            if r["held_out"] == "roast"
            and r["input"] == key
            and r["method"] in ("ols", method)
        ]
        z = np.array([[float(r[k]) for k in ["abs_tds", "abs_agtron"]] for r in p])
        rep = np.array(
            [
                [float(r[k]) for k in ["tds_mae", "agtron_mae"]]
                for r in s
                if r["held_out"] == "roast"
                and r["input"].startswith(key + "_trial")
                and r["method"] == method
            ]
        )
        if key == "charge":
            base = z
        print(
            method,
            key,
            z.mean(0).round(4),
            (100 * (1 - z.mean(0) / base.mean(0))).round(1),
            (z.reshape(6, 5, 2).mean(1) < base.reshape(6, 5, 2).mean(1)).sum(0),
            rep.round(3).tolist(),
        )
        if method == "ridge":
            print(z.reshape(6, 5, 2).mean(1).round(3).T)
