"""Check aggregate arithmetic without any restricted records or dependencies."""
import argparse
import json
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("file", type=Path, help="Local JSON file with per-split MADE and MLP measurements")
data = json.loads(parser.parse_args().file.read_text())
for name, row in data.items():
    n = row["pairs"]
    assert n == 5000
    for model in ("MADE", "MLP"):
        m = row[model]
        assert m["exact"] == m["exact_count"] / n
        assert m["agreement"] == m["agree_count"] / m["eligible"]
    m = row["MADE"]
    diff = (m["exact_count"] - row["MLP"]["exact_count"]) / n
    assert abs(diff - m["difference"]) < 1e-10
    lo, hi = m["ci95"]
    assert lo < diff < hi
    print(f"{name:10} MADE {m['exact']:.1%}   MLP {row['MLP']['exact']:.1%}   gap {diff*100:+.1f} points")
