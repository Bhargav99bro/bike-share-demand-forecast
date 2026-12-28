"""One-day-ahead Capital Bikeshare demand. Run from any working directory."""
import argparse
import csv
import hashlib
import io
import json
from datetime import date, timedelta
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parent
URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"
SHA = "b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401"
START = date(2011, 1, 1)
VALID = date(2012, 4, 1)
TEST = date(2012, 7, 1)
WINDOW = 28


def load(path=ROOT / "bikes.zip"):
    if path.exists():
        raw = path.read_bytes()
    else:
        with urlopen(URL, timeout=60) as response:
            raw = response.read()
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("Unexpected archive. Check UCI source and version.")
    with ZipFile(io.BytesIO(raw)) as z:
        rows = list(csv.DictReader(io.StringIO(z.read("day.csv").decode())))
    if len(rows) != 731:
        raise ValueError("Expected two complete years")
    for i, r in enumerate(rows):
        if date.fromisoformat(r["dteday"]) != START + timedelta(days=i):
            raise ValueError("Date gap or duplicate")
        if int(r["cnt"]) < 0 or int(r["cnt"]) != int(r["casual"]) + int(r["registered"]):
            raise ValueError("Invalid count")
    if not path.exists():
        path.write_bytes(raw)
    return rows


def features(day, holiday, history):
    """History ends yesterday. No access to target-day observations."""
    h = np.asarray(history[-WINDOW:], dtype=float)
    if len(h) != WINDOW or not np.isfinite(h).all() or (h < 0).any():
        raise ValueError("Need 28 consecutive nonnegative daily counts")
    phase = 2 * np.pi * (day.timetuple().tm_yday - 1) / 365.25
    return [h[-1], h[-2], h[-7], h[-14], h[-7:].mean(), h.mean(),
            h[-3:].mean(), h[-7::-7].mean(), np.sin(phase), np.cos(phase),
            int(holiday), *[int(day.weekday() == k) for k in range(6)]]


def design(rows):
    counts = np.array([int(r["cnt"]) for r in rows])
    days = np.array([date.fromisoformat(r["dteday"]) for r in rows[WINDOW:]])
    x = [features(day, rows[i]["holiday"], counts[i-WINDOW:i])
         for i, day in enumerate(days, WINDOW)]
    return days, np.array(x), counts[WINDOW:]


def fit(x, y, alpha):
    # Standardization and intercept are estimated within this fit only.
    center, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale == 0] = 1
    z = (x - center) / scale
    weights = np.linalg.solve(z.T @ z + alpha * np.eye(z.shape[1]), z.T @ (y - y.mean()))
    return lambda a: np.maximum(0, y.mean() + ((a - center) / scale) @ weights)


def metrics(y, pred):
    e = pred - y
    return dict(n=len(y), mae=float(abs(e).mean()), rmse=float(np.sqrt((e**2).mean())),
                bias=float(e.mean()))


def evaluate(rows):
    days, x, y = design(rows)
    train = days < VALID
    val = (days >= VALID) & (days < TEST)
    test = days >= TEST
    scores = {a: metrics(y[val], fit(x[train], y[train], a)(x[val]))
              for a in (1, 10, 100, 500)}
    alpha = min(scores, key=lambda a: scores[a]["mae"])
    model = fit(x[~test], y[~test], alpha)
    pred, base, actual = model(x[test]), x[test, 2], y[test]
    records = [dict(day=str(d), actual=int(v), baseline=int(b), ridge=round(float(p), 2),
                    weather=int(r["weathersit"]), error=round(float(p-v), 2))
               for d, v, b, p, r in zip(days[test], actual, base, pred, rows[-len(pred):], strict=True)]
    groups = {"all": np.ones(len(pred), dtype=bool), "weekend": np.array([d.weekday() >= 5 for d in days[test]])}
    groups["weekday"] = ~groups["weekend"]
    for w in sorted({r["weather"] for r in records}):
        groups[f"weather_{w}"] = np.array([r["weather"] == w for r in records])
    report = dict(validation=scores, validation_baseline=metrics(y[val], x[val, 2]),
                  alpha=alpha, test={k: {name: metrics(actual[m], p[m])
                  for name, p in [("baseline", base), ("ridge", pred)]} for k, m in groups.items()})
    return report, records, model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--date", type=date.fromisoformat, help="Replay one test day")
    parser.add_argument("--history", type=int, nargs=28, help="Counts oldest to newest")
    parser.add_argument("--holiday", action="store_true", help="Target date is a holiday")
    args = parser.parse_args()
    report, records, model = evaluate(load())
    if args.history:
        if not args.date or args.date < TEST or min(args.history) < 0:
            parser.error("Supply 28 nonnegative counts and a date from July 2012 onward")
        estimate = model(features(args.date, args.holiday, args.history))
        print(f"{args.date} | ridge {estimate:.0f} | weekly baseline {args.history[-7]}")
        return
    if args.holiday:
        parser.error("--holiday requires --history")
    if args.date:
        for row in records:
            if row["day"] == str(args.date):
                print(json.dumps(row, indent=2))
                return
        parser.error("Choose 2012-07-01 through 2012-12-31")
    with (ROOT / "predictions.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    (ROOT / "metrics.json").write_text(json.dumps(report, indent=2))
    template = (ROOT / "template.html").read_text(encoding="utf8")
    (ROOT / "demo.html").write_text(template.replace("__DATA__", json.dumps(records)), encoding="utf8")
    print(report["alpha"], report["test"]["all"])


if __name__ == "__main__":
    main()
