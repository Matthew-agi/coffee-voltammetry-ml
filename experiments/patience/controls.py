from experiment import *

# When validating on roast b inside outer fold a, derive decay timing only from the other four roasts.
triples = list(itertools.combinations(range(6), 3))


def inner_trigger(net, pair, j, p):
    errors = []
    for triple in triples:
        if not set(pair).issubset(triple):
            continue
        (other,) = set(triple) - set(pair)
        with np.load(path(net + "_stable", triple)) as d:
            offset = 5 * triple.index(other)
            pred = d["pred"].astype(float).mean(0)[:, offset : offset + 5, j]
            errors.append(abs(pred - y[r == other, j]).mean(1))
            epochs = d["epochs"]
    best = np.inf
    for t, v in zip(epochs, np.mean(errors, 0)):
        if t < 15:
            continue
        if v < best:
            best = v
            last = t
        if t - last >= p:
            return int(t)
    return 120


def extra():
    for net in ["gru", "cnn", "hybrid"]:
        for f in pairs + outer:
            yield net + "_wsdfixed", f, 60
        for f in pairs:
            for j in [0, 1]:
                for p in [5, 15, 30]:
                    yield f"{net}_wsd{p}_{j}", f, inner_trigger(net, f, j, p)


if __name__ == "__main__":
    with ProcessPoolExecutor(int(sys.argv[1])) as pool:
        list(
            pool.map(
                fit,
                [
                    (net + "_stable", t, 0)
                    for net in ["gru", "cnn", "hybrid"]
                    for t in triples
                ],
            )
        )
        list(pool.map(fit, extra()))
