from evaluate import *

a = evaluate()
for m in models:
    for j in [1, 2]:
        print(m, j)
        for s in schedules:
            f, l = min((a[m, s, l][-1, j], l) for l in rates)
            z = a[m, s, l]
            b, p, t = min((v[j], l1, v[0]) for l1 in rates for v in a[m, s, l1])
            print(
                "%12s  %.5f at %g  min %.5f e%d  all %.5f at %g e%d"
                % (s, f, l, z[:, j].min(), z[z[:, j].argmin(), 0], b, p, t)
            )
        d = np.array(
            [
                a[m, s + "_warm", l][-1, j] / a[m, s, l][-1, j] - 1
                for s in ["linear", "cosine"]
                for l in rates
            ]
        )
        print("warm wins", sum(d < 0), "med", round(np.median(d) * 100, 2))
