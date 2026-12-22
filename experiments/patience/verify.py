from analyze import *


def verify():
    count = 0
    for f in Path("runs").glob("*.npz"):
        with np.load(f) as d:
            ep = d["epochs"]
            p = d["pred"]
            n = len(d["fold"])
            assert (
                p.shape[:3] == (3, len(ep), 5 * n)
                and np.isfinite(p).all()
                and np.isfinite(d["loss"]).all()
            )
            if "stable" not in f.name:
                assert d["lr"][-1] == 0
            count += 1
    assert count == 1014 + 60 + 333 + 108, count
    print(count, "fold fits,", count * 3, "model fits")
    for k, p in [
        (
            "gru_300_10",
            "../schedules/cosine_warm/gru_10_55_pos_raw_8_0.075_both_0_0.01.npz",
        ),
        ("cnn_300_0", "../schedules/cosine/cnn_2_55_pos_rich_8_0.03_both_0_0.01.npz"),
    ]:
        if Path(p).exists():
            a = np.stack([np.load(path(k, f))["pred"] for f in outer])
            assert np.array_equal(a, np.load(p)["pred"])
            print(k, "reproduced")
    for k, f, t in list(wsd()) + list(extra()):
        ep, a, lr, q, loss = load(k, f)
        assert (
            t == q
            and ep[-1] == t + 30
            and np.isclose(lr[ep == 15], lr[ep == t], atol=1e-15, rtol=0)
        ), (k, f, t, q, lr[ep == 15], lr[ep == t])
        baseline = load(k.split("_")[0] + "_wsdfixed", f)
        mask = ep <= min(t, 60)
        assert np.allclose(a[mask], baseline[1][: mask.sum()])
        if len(f) == 1 and "fixed" not in k:
            ep2, b, lr2, _, _ = load(k.replace("wsd", "matched"), f)
            assert np.array_equal(ep, ep2) and np.allclose(a[ep <= 15], b[ep <= 15])
    print("WSD control, trigger and shared trajectory checks passed")
    for j in range(2):
        for k in keys(j):
            for i in range(6):
                if "wsd" not in k:
                    ep, v = validation(k, i, j)
                    assert np.allclose(
                        v,
                        np.mean([trace(k, i, j, b)[1] for b in range(6) if b != i], 0),
                    )
    print("inner fold indexing checked")


if __name__ == "__main__":
    verify()
