import os
from analyze import *


def control(arg):
    k, f, t = arg
    net = k.split("_")[0]
    _, lr, _, w, h = cfg[net + "_stable"]
    name = k.replace("wsd", "matched")
    cfg[name] = (net, lr, t + 30, w, h)
    fit((name, f, 0))


def report():
    rows = []
    for k, f, t in wsd():
        j = int(k[-1])
        i = f[0]
        c = k.replace("wsd", "matched")
        ep, e, lr, _, _ = trace(k, i, j)
        e2, b, lr2, _, _ = trace(c, i, j)
        assert np.array_equal(ep, e2) and np.allclose(e[ep <= 15], b[ep <= 15])
        rows.append(
            dict(
                target=targets[j],
                key=k,
                roast=i,
                trigger=t,
                end=t + 30,
                wsd=e[-1],
                cosine=b[-1],
                delta=e[-1] - b[-1],
            )
        )
    write("matched", rows)
    for key in sorted(set(x["key"] for x in rows)):
        a = [x for x in rows if x["key"] == key]
        print(
            key,
            np.round(
                [np.mean([x[q] for x in a]) for q in ["wsd", "cosine", "delta"]], 5
            ),
            sum(x["delta"] < 0 for x in a),
        )


if __name__ == "__main__":
    with ProcessPoolExecutor(int(os.environ.get("COFFEE_WORKERS", "2"))) as pool:
        list(pool.map(control, wsd()))
    report()
