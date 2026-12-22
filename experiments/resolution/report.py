import sys
from aggregate import *
from grid import candidates
from refine import more
from train import job
from inspect import signature


def path(args):
    b = signature(job).bind(**args)
    b.apply_defaults()
    a = b.arguments
    return "_".join(
        str(int(v)) if k == "physical" else str(v) for k, v in a.items() if k != "stage"
    )


outside = {path(k) for k in list(candidates()) + list(more())}
inn = {
    path(k)
    for k in list(candidates()) + list(more())
    if not (k.get("physical") or (k.get("mode") == "gru" and k.get("n", 55) > 55))
}
for name, expected in [("outside", outside), ("inner", inn)]:
    done = {p.stem for p in Path(name).glob("*.npz")}
    print(name, len(done), "/", len(expected), "missing", sorted(expected - done))
    assert done <= expected
    if "--strict" in sys.argv:
        assert done == expected
summarize()


def get(filename):
    return list(csv.DictReader(open(filename + ".csv")))


records = get("neural")


def score(**kwargs):
    c = path(kwargs)
    return [
        next(
            (
                float(a["mae"])
                for a in records
                if a["target"] == t and a["configuration"] == c and a["epoch"] == "150"
            ),
            np.nan,
        )
        for t in ["tds", "agtron"]
    ]


with open("resolution.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(
        [
            "bins",
            "cnn_tds",
            "cnn_agtron",
            "gru_tds",
            "gru_agtron",
            "cnn_dilated_tds",
            "cnn_dilated_agtron",
            "cnn_rich_cycle_tds",
            "cnn_rich_cycle_agtron",
            "pls5_tds",
            "pls3_agtron",
        ]
    )
    for n in [22, 55, 110, 220, 550, 1101]:
        a = [
            n,
            *score(n=n),
            *score(mode="gru", n=n),
            *score(n=n, physical=n > 55),
            *score(c=2, feat="rich", n=n),
        ]
        for k in ["pls5", "pls3"]:
            a.append(
                float(
                    next(
                        v["roast_mae"]
                        for v in get("fixed")
                        if v["bins"] == str(n)
                        and v["model"] == k
                        and v["target"] == ("tds" if k == "pls5" else "agtron")
                    )
                )
            )
        w.writerow(a)
        print(np.array(a).round(4))
