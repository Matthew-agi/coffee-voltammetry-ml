from patience import *
from analyze import read
from common import d as archive


def checks():
    x = features("cnn").numpy()
    assert x.shape == (30, 6, 1101)
    assert np.array_equal(x[:, 0], A[:, :1101].astype("f")) and np.array_equal(
        x[:, 1], A[:, 1100:2201][:, ::-1].astype("f")
    )
    assert np.array_equal(
        np.concatenate([x[:, 0], x[:, 1, -2::-1]], 1), A[:, :2201].astype("f")
    )
    assert np.array_equal(x, inputs(2, 1101, "rich").numpy())
    print("Every unbinned leg and derivative verified against single-sample bins.")
    for k in cfg:
        for f in outer:
            with np.load(path(k, f)) as d:
                assert (
                    d["lr"][0] == float(k.split("_")[-1])
                    and d["lr"][-1] == 0
                    and d["epochs"][-1] == 150
                )
    for arch in ["plain2", "res4", "plain4"]:
        torch.manual_seed(2026)
        m = Deep(arch, 1)
        torch.manual_seed(2026)
        m2 = Net(Spec(8, arch))
        z = prep((0,))[1].cpu()
        assert torch.equal(m(z), m2(z))
    print("CPU architecture equivalence verified")
    plan = json.loads(Path("plan.json").read_text())
    assert len(plan) == 6
    stable = Spec(*plan["duration"][-1])._replace(schedule="stable", steps=120)
    for f in pairs:
        with np.load(file(stable, f)) as d:
            assert (
                tuple(d["fold"]) == f
                and np.isfinite(d["pred"]).all()
                and d["pred"].shape == (3, 27, 10, 2)
            )
    for a in map(lambda v: Spec(*v), plan["wsd"]):
        for i in range(6):
            ep, err, t = trace(a, i)
            assert (
                (start(stable, i, a.patience) if a.patience else 60) == t == ep[-1] - 30
            )
            with np.load(file(a, (i,))) as s:
                lr = s["lr"]
                assert (
                    np.isclose(lr[ep == 15], a.lr)
                    and np.isclose(lr[ep == t], a.lr)
                    and lr[-1] == 0
                )
    print("All WSD triggers checked")
    allfiles = list(Path("runs").glob("*.npz")) + list(Path("screen").glob("*.npz"))
    assert (
        len(allfiles)
        == (len(cfg) + len(set(tuple(spec) for v in plan.values() for spec in v))) * 6
        + 15
    )
    print(len(allfiles) * 3, "fits")


if __name__ == "__main__":
    checks()
