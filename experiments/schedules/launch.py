import sys, time, os
from design import *
from concurrent.futures import ProcessPoolExecutor


def run(arg):
    import train

    m, s, lr = arg
    train.job(stage=s, lr=lr, **models[m])


if __name__ == "__main__":
    tasks = [
        (m, s, lr)
        for lr in [0.03, 0.2, 0.01, 0.05, 0.02, 0.075, 0.1, 0.003]
        for s in schedules
        for m in models
    ]
    with ProcessPoolExecutor(int(sys.argv[1])) as ex:
        list(ex.map(run, tasks))
