from analyze import *


def pack(*args):
    return [np.round(z, 7).tolist() for z in args]


data = {}
for j in [0, 1]:
    for net in nets:
        for p in [5, 15, 30]:
            k = f"{net}_wsd{p}_{j}"
            for i in range(6):
                ep, e, lr, t, loss = trace(k, i, j)
                ec, c, cl, _, _ = trace(k.replace("wsd", "matched"), i, j)
                ei, v = validation(net + "_stable", i, j)
                mask = (ei >= 15) & (ei <= t)
                data[f"{net}_{j}_{p}_{i}"] = pack(
                    ep, e, lr, c, cl, ei[mask], v[mask]
                ) + [t]
Path("viewer.html").write_text(
    Path("viewer.tpl")
    .read_text()
    .replace("DATA_HERE", json.dumps(data, separators=(",", ":")))
)
