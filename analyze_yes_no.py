import sys
import json
import numpy as np

KEYS = ["base", "irrel_by_llm", "nonrel"]

LABEL = {
    "base":         "D                    (full doc)",
    "irrel_by_llm": "D − E_L              (remove LLM-highlighted)",
    "nonrel":       "D − E_H              (remove human/gold-highlighted)",
}


def load_rows(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def filter_complete_rows(rows, keys=KEYS):
    """Keep only rows where every experiment has valid p_yes, p_no
    (and binary_entropy), i.e. the same Q-D pair exists in all keys."""
    complete = []
    for r in rows:
        ok = True
        for ex in keys:
            if r.get(f"p_yes_{ex}") is None or r.get(f"p_no_{ex}") is None:
                ok = False
                break
            if r.get(f"binary_entropy_{ex}") is None:
                ok = False
                break
        if ok:
            complete.append(r)
    return complete


def collect(rows, ex):
    """Return (p_yes, p_no) arrays. Assumes rows already filtered."""
    yes = [r[f"p_yes_{ex}"] for r in rows]
    no  = [r[f"p_no_{ex}"]  for r in rows]
    return np.asarray(yes), np.asarray(no)


def main(path):
    rows = load_rows(path)
    original_n = len(rows)

    # ---- Enforce identical Q-D pairs across all experiments ----
    rows = filter_complete_rows(rows)
    dropped = original_n - len(rows)
    print(f"Loaded {original_n} rows from {path}")
    if dropped:
        print(f"Dropped {dropped} rows (Q-D pair missing in one or more experiments)")
    print(f"Using {len(rows)} Q-D pairs present in all experiments: {KEYS}\n")

    # ---------- per-row table (first 20) ----------
    print(f"{'qid':>6} {'docid':>12} | "
          f"{'P(yes|D)':>11} {'P(yes|D−E_L)':>12} {'P(yes|D−E_H)':>12} | "
          f"{'Δ_L':>7} {'Δ_H':>7}")
    print("-" * 80)
    for r in rows:
        py_b = r["p_yes_base"]
        py_l = r["p_yes_irrel_by_llm"]
        py_h = r["p_yes_nonrel"]
        d_l = py_b - py_l   # drop when removing LLM-highlighted
        d_h = py_b - py_h   # drop when removing human-highlighted
        print(f"{str(r['qid']):>6} {str(r['docid']):>12} | "
              f"{py_b:>11.4f} {py_l:>12.4f} {py_h:>12.4f} | "
              f"{d_l:>+7.4f} {d_h:>+7.4f}")

    # ---------- aggregate ----------
    print("\n" + "=" * 80)
    print("AGGREGATE  (mean ± std, over the SAME Q-D pairs for every experiment)")
    print("=" * 80)
    print(f"{'experiment':<40} {'n':>5} {'mean P(yes)':>13} "
          f"{'std':>8} {'mean P(no)':>12} {'mean H_bin':>12}")
    print("-" * 92)

    stats = {}
    for ex in KEYS:
        yes, no = collect(rows, ex)
        h = np.array([r[f"binary_entropy_{ex}"] for r in rows])
        stats[ex] = {"p_yes": yes, "p_no": no, "h": h}
        print(f"{LABEL[ex]:<40} {len(yes):>5} "
              f"{yes.mean():>13.4f} {yes.std():>8.4f} "
              f"{no.mean():>12.4f} {h.mean():>12.4f}")

    # ---------- paired deltas ----------
    # Since rows are aligned by construction, the arrays are all the same length.
    print("\n" + "=" * 80)
    print("PAIRED Δ P(yes)   (base minus experiment)")
    print("=" * 80)
    py_base = stats["base"]["p_yes"]
    for ex in ["irrel_by_llm", "nonrel"]:
        py_ex = stats[ex]["p_yes"]
        assert len(py_base) == len(py_ex), "rows are not aligned!"
        d = py_base - py_ex
        print(f"base − {ex:<16}  n={len(d):>5}  "
              f"mean Δ={d.mean():+.4f}  "
              f"median Δ={np.median(d):+.4f}  "
              f"std={d.std():.4f}  "
              f"frac>0={np.mean(d > 0):.3f}")

    # ---------- LLM vs human contrast ----------
    d_l = py_base - stats["irrel_by_llm"]["p_yes"]
    d_h = py_base - stats["nonrel"]["p_yes"]

    print("\n" + "=" * 80)
    print("Δ_L vs Δ_H  (paired, same rows)")
    print("=" * 80)
    print(f"  n                                   = {len(d_l)}")
    print(f"  mean Δ_L (remove LLM-highlighted)   = {d_l.mean():+.4f}")
    print(f"  mean Δ_H (remove human-highlighted) = {d_h.mean():+.4f}")
    print(f"  mean (Δ_L − Δ_H)                    = {(d_l - d_h).mean():+.4f}")
    print(f"  frac rows where Δ_L > Δ_H           = {np.mean(d_l > d_h):.3f}")
    print(f"  frac rows where Δ_L < Δ_H           = {np.mean(d_l < d_h):.3f}")
    print(f"  frac rows where Δ_L == Δ_H          = {np.mean(d_l == d_h):.3f}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python3 analyze_yes_no.py <judge_logits_*.jsonl>")
        sys.exit(1)
    main(sys.argv[1])
