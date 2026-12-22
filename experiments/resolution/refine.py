from train import job, res
import sys


def more():
    for n in [1101, 550, 220, 110, 22]:
        yield dict(c=2, n=n, feat="rich")
    for lr in [0.003, 0.03]:
        yield dict(c=2, lr=lr, feat="rich")
    for h in [4, 16]:
        yield dict(c=2, h=h, feat="rich")
    for h in [4, 16]:
        yield dict(c=1, n=22, h=h)
    for lr in [0.003, 0.03]:
        yield dict(c=1, n=22, lr=lr)
    for k in [dict(c=1, n=22), dict(c=2, feat="rich")]:
        for head in ["heads", "tds" if k["c"] == 2 else "agtron"]:
            yield dict(**k, head=head)


if __name__ == "__main__":
    for i, k in enumerate(more()):
        if i % 4 != int(sys.argv[1]):
            continue
        for stage in ["outside", "inner"]:
            job(**k, stage=stage)
