from sweep import *


def start(a, i, p):
    errs = []
    for f in pairs:
        if i not in f:
            continue
        b = f[1 - f.index(i)]
        j = 5 * f.index(b)
        with np.load(file(a, f)) as d:
            err = abs(d["pred"].astype(float).mean(0)[:, j : j + 5] - y[r == b]).mean(1)
            errs.append(err)
            epochs = d["epochs"]
    v = np.mean(errs, 0)
    best = np.inf
    for t, x in zip(epochs, v):
        if t < 15:
            continue
        if np.prod(x) < best:
            best = np.prod(x)
            last = t
        if t - last >= p:
            return int(t)
    return 120


def main():
    info = json.loads(Path("plan.json").read_text())
    a = Spec(*info["duration"][-1])
    plateau = a._replace(schedule="stable", steps=120)
    for f in pairs:
        fit7(plateau, f)
    choices = []
    for p in [5, 15, 30, 0]:
        test = a._replace(schedule="wsd", patience=p)
        triggers = [start(plateau, i, p) if p else 60 for i in range(6)]
        for i, t in enumerate(triggers):
            fit7(test, (i,), t)
        choices.append(list(test))
        print(p, triggers, score(test), flush=True)
    info["wsd"] = choices
    Path("plan.json").write_text(json.dumps(info))


if __name__ == "__main__":
    main()
