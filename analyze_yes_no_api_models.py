""" Analyze judge outputs for HF (probabilities) and API (hard labels).

Usage:
    python3 analyze_yes_no.py <judge_logits_*.jsonl>
"""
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
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def detect_schema(rows):
    """Return 'prob' (HF) or 'label' (API)."""
    for r in rows:
        if any(f"p_yes_{ex}" in r for ex in KEYS):
            return "prob"
        if any(f"answer_{ex}" in r for ex in KEYS):
            return "label"
    raise SystemExit("Could not detect schema: no p_yes_* or answer_* fields")


# ------------------------------------------------------------------
#  Metric extraction — one value per (row, ex)
# ------------------------------------------------------------------
def metric_prob(r, ex):
    """HF: return P(yes|D_ex) ∈ [0,1], or None."""
    v = r.get(f"p_yes_{ex}")
    return v if v is not None else None


def metric_label(r, ex):
    """API: map 'yes'→1, 'no'→0, anything else→None."""
    v = r.get(f"answer_{ex}")
    if v == "yes":
        return 1.0
    if v == "no":
        return 0.0
    return None


METRIC = {"prob": metric_prob, "label": metric_label}


# ------------------------------------------------------------------
#  Row filtering — enforce identical Q-D pairs across all experiments
# ------------------------------------------------------------------
def filter_complete_rows(rows, schema):
    """Keep only rows whose metric is non-None for EVERY key.

    This guarantees aggregate/paired statistics are computed over
    exactly the same set of (qid, docid) pairs for all three experiments.
    """
    fn = METRIC[schema]
    return [r for r in rows if all(fn(r, ex) is not None for ex in KEYS)]


def collect(rows, ex, schema):
    """Return np.array of per-row metric values. Rows are pre-filtered,
    so no None values remain for any key."""
    fn = METRIC[schema]
    return np.array([fn(r, ex) for r in rows])


def collect_paired(rows, schema):
    """Return dict ex -> np.array of metric values in the same row order.

    Rows are pre-filtered, so all arrays have identical length and are
    index-aligned.
    """
    fn = METRIC[schema]
    return {ex: np.array([fn(r, ex) for r in rows]) for ex in KEYS}


# ------------------------------------------------------------------
#  Main
# ------------------------------------------------------------------
def main(path):
    raw_rows = load_rows(path)
    schema = detect_schema(raw_rows)
    unit = "P(yes)" if schema == "prob" else "yes-rate"

    rows = filter_complete_rows(raw_rows, schema)
    dropped = len(raw_rows) - len(rows)
    print(f"Loaded {len(raw_rows)} rows from {path}")
    if dropped:
        print(f"Dropped {dropped} rows (metric missing in one or more "
              f"experiments)")
    print(f"Using {len(rows)} Q-D pairs present in all experiments: {KEYS}")
    print(f"Detected schema: {schema}  (reporting {unit})\n")

    if not rows:
        print("No rows left after filtering; nothing to report.")
        return

    # ---------- per-row preview (all rows now complete) ----------
    fn = METRIC[schema]
    print(f"{'qid':>6} {'docid':>12} | "
          f"{'D':>8} {'D−E_L':>8} {'D−E_H':>8} | "
          f"{'Δ_L':>8} {'Δ_H':>8}")
    print("-" * 76)
    for r in rows:
        vals = {ex: fn(r, ex) for ex in KEYS}
        d_l = vals["base"] - vals["irrel_by_llm"]
        d_h = vals["base"] - vals["nonrel"]
        print(f"{str(r['qid']):>6} {str(r['docid']):>12} | "
              f"{vals['base']:>8.4f} {vals['irrel_by_llm']:>8.4f} "
              f"{vals['nonrel']:>8.4f} | "
              f"{d_l:>+8.4f} {d_h:>+8.4f}")

    # ---------- aggregate (same rows for every experiment) ----------
    print("\n" + "=" * 80)
    print(f"AGGREGATE  ({unit}, over the same {len(rows)} Q-D pairs)")
    print("=" * 80)
    print(f"{'experiment':<40} {'n':>5} {'mean':>10} {'std':>8}")
    print("-" * 68)
    stats = {}
    for ex in KEYS:
        v = collect(rows, ex, schema)
        stats[ex] = v
        print(f"{LABEL[ex]:<40} {len(v):>5} "
              f"{v.mean():>10.4f} {v.std():>8.4f}")

    # ---------- paired deltas (aligned by construction) ----------
    print("\n" + "=" * 80)
    print(f"PAIRED Δ {unit}   (base − experiment, same rows)")
    print("=" * 80)
    paired = collect_paired(rows, schema)
    n = len(paired["base"])
    print(f"Rows usable for paired analysis: {n}")

    base_arr = paired["base"]
    for ex in ["irrel_by_llm", "nonrel"]:
        ex_arr = paired[ex]
        assert len(ex_arr) == n, "rows are not aligned!"
        d = base_arr - ex_arr
        print(f"  base − {ex:<16}  "
              f"mean Δ={d.mean():+.4f}  "
              f"median={np.median(d):+.4f}  "
              f"std={d.std():.4f}  "
              f"frac>0={np.mean(d > 0):.3f}  "
              f"frac<0={np.mean(d < 0):.3f}  "
              f"frac=0={np.mean(d == 0):.3f}")

    # ---------- head-to-head ----------
    ex_l = paired["irrel_by_llm"]
    ex_h = paired["nonrel"]
    d_l = base_arr - ex_l
    d_h = base_arr - ex_h

    print("\n" + "=" * 80)
    print("Δ_L vs Δ_H  (paired, same rows)")
    print("=" * 80)
    print(f"  mean Δ_L (remove LLM-highlighted)   = {d_l.mean():+.4f}")
    print(f"  mean Δ_H (remove human-highlighted) = {d_h.mean():+.4f}")
    print(f"  mean (Δ_L − Δ_H)                    = {(d_l - d_h).mean():+.4f}")
    print(f"  frac rows where Δ_L > Δ_H           = {np.mean(d_l > d_h):.3f}")
    print(f"  frac rows where Δ_L < Δ_H           = {np.mean(d_l < d_h):.3f}")
    print(f"  frac rows where Δ_L == Δ_H          = {np.mean(d_l == d_h):.3f}")

    # explicit 2x2 flip table — only meaningful for API/hard-label rows
    if schema == "label":
        print("\n" + "=" * 80)
        print("Flip counts (hard labels only)")
        ny_sets = {}
        print("=" * 80)
        for ex in ["irrel_by_llm", "nonrel"]:
            ex_arr = paired[ex]
            yy = int(np.sum((base_arr == 1) & (ex_arr == 1)))
            yn = int(np.sum((base_arr == 1) & (ex_arr == 0)))
            ny = int(np.sum((base_arr == 0) & (ex_arr == 1)))
            nn = int(np.sum((base_arr == 0) & (ex_arr == 0)))
            print(f"  base vs {ex:<16}  "
                  f"yes→yes={yy:>4}  yes→no={yn:>4}  "
                  f"no→yes={ny:>4}  no→no={nn:>4}")
            # --- no→yes set: base said "no", experiment said "yes" ---
            ny_idx = np.where((base_arr == 0) & (ex_arr == 1))[0]
            ny_sets[ex] = [(rows[i]["qid"], rows[i]["docid"]) for i in ny_idx]
            print(f"\n  no→yes set for {ex} ({len(ny_idx)} pairs):")
            for qid, docid in ny_sets[ex]:
                print(f"    qid={qid}  docid={docid}")
            print()

        # pairs that flip no→yes under BOTH removals
        both = set(ny_sets["irrel_by_llm"]) & set(ny_sets["nonrel"])
        print(f"  no→yes under BOTH removals: {len(both)} pairs")
        for qid, docid in sorted(both, key=str):
            print(f"    qid={qid}  docid={docid}")


    # ---------- mean_yes if present (same filtered rows) ----------
    mv = np.array([r["mean_yes"] for r in rows
                   if r.get("mean_yes") is not None])
    if len(mv):
        print(f"\nmean_yes (already in file, over "
              f"{'+'.join(KEYS)}): "
              f"n={len(mv)}  mean={mv.mean():.4f}  std={mv.std():.4f}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python3 analyze_yes_no.py <judge_logits_*.jsonl>")
        sys.exit(1)
    main(sys.argv[1])
