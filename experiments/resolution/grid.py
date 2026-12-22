from train import job, res
import sys


def candidates():
    for c in [1, 2]:
        for n in res:
            yield dict(c=c, n=n)
        for n in [110, 220, 550, 1101]:
            yield dict(c=c, n=n, physical=True)
        for norm in ["center", "sample", "channel", "global", "fixed", "dual"]:
            yield dict(c=c, norm=norm)
        for feat in ["grad", "rich"]:
            for norm in ["pos", "center"]:
                yield dict(c=c, norm=norm, feat=feat)
        for h in [4, 16]:
            yield dict(c=c, h=h)
        for lr in [0.003, 0.03]:
            yield dict(c=c, lr=lr)
        for head in ["heads", "tds", "agtron"]:
            yield dict(c=c, head=head)
        for wd in [0.0, 0.1]:
            yield dict(c=c, wd=wd)
    for mode in ["cnn", "hybrid", "gru"]:
        yield dict(c=10, mode=mode)
    yield dict(c=2, mode="gru")
    for n in res:
        yield dict(mode="gru", n=n)


if __name__ == "__main__":
    a, b = map(int, sys.argv[1:3])
    stage = sys.argv[3]
    for i, k in enumerate(candidates()):
        if stage == "inner" and (
            k.get("physical") or (k.get("mode") == "gru" and k.get("n", 55) > 55)
        ):
            continue
        if i % b == a:
            job(**k, stage=stage)
