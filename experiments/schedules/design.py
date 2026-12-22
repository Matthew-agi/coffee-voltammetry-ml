import math

rates = [0.003, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1, 0.2]
models = {
    "gru": dict(mode="gru", c=10),
    "rich": dict(c=2, feat="rich"),
    "heads": dict(c=2, head="heads"),
}
schedules = ["constant", "linear", "linear_warm", "cosine", "cosine_warm"]


def mult(s, step):
    if s == "constant":
        return 1.0
    warm = s.endswith("_warm")
    start = 30 if warm else 1
    if step <= start:
        return step / start
    f = (step - start) / (300 - start)
    return 1 - f if s.startswith("linear") else 0.5 * (1 + math.cos(math.pi * f))
