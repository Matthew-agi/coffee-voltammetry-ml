from eval_train import job
import sys

lr = float(sys.argv[1])
for opts in [dict(mode="gru", c=10), dict(c=2, head="heads"), dict(c=2, feat="rich")]:
    job(lr=lr, **opts)
