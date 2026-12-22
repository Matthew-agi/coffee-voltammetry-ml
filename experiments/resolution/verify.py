from common import *
import csv

os.chdir(Path(__file__).resolve().parent)
for k in ["CNN", "GRU"]:
    for c in [1, 2, 10]:
        p = Path(f"outside/{k.lower()}_{c}_55_pos_raw_8_0.01_both_0_0.01.npz")
        if p.exists():
            actual = np.load(p)["pred"][:, :, 4].transpose(1, 0, 2, 3).reshape(3, 30, 2)
            old = np.array(
                [
                    a[4:]
                    for a in csv.reader(open("../features/" + k + ".csv"))
                    if a[:2] == ["roast", str(c)]
                ],
                float,
            ).reshape(3, 30, 2)
            print(k, c, np.max(abs(actual - old)))
for d in ["outside", "inner"]:
    for p in sorted(Path(d).glob("*.npz")):
        v = np.load(p)
        assert np.isfinite(v["pred"]).all() and np.isfinite(v["stats"]).all()
        assert v["pred"].shape[:2] == ((6, 3) if d == "outside" else (15, 3))
print("passed")
