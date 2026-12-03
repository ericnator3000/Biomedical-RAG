import argparse 
import csv
from pathlib import Path
from biorag.kg.store import KGStore

def layer_stats(exp_id, initial, final):
    """Compares initial and final KGs to calculate promotion stats and total no. of trusted and learned triples"""
    promoted = 0
    for key, t in final.triples.items():
        before = initial.triples.get(key)
        if t.layer == "trusted" and t.source == "llm" and (before is None or before.layer == "learned"):
            promoted += 1
    counts = final.size()
    return{ "exp_id" : exp_id,
           "promoted" : promoted,
           "blocked" : counts["learned"],
           "learned_total" : counts["learned"],
           "trusted_total" : counts["trusted"]}

def write_stats(row, path="results/layer_stats.csv"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["exp_id",
           "promoted",
           "blocked",
           "learned_total",
           "trusted_total"]
    rows = []
    if path.exists():
        with path.open(newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["exp_id"] != row["exp_id"]]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows + [row])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("exp_id")
    parser.add_argument("initial")
    parser.add_argument("final")
    args = parser.parse_args()
    initial = KGStore.load(args.initial)
    final = KGStore.load(args.final)
    row = layer_stats(args.exp_id, initial=initial, final=final)
    write_stats(row)

if __name__ == "__main__":
    main()