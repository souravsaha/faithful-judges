""" Run as python3 study_out.py llm-output """ 
import sys
import json
import math
from utils import yes_no_probs_and_entropy
from typing import List

# output_file = "./judge_logits_2010_variation1.jsonl"
# output_file = "./judge_logits_2010_variation1_llama-70B.jsonl"
output_file = sys.argv[1]

# -----------------------------
# Effect size: paired Cohen's d
# -----------------------------
def cohens_d_paired(x: List[float], y: List[float]) -> float:
    assert len(x) == len(y)
    n = len(x)
    if n < 2:
        return float("nan")

    diffs = [xi - yi for xi, yi in zip(x, y)]
    mean_diff = sum(diffs) / n
    var_diff = sum((d - mean_diff) ** 2 for d in diffs) / (n - 1)
    sd_diff = math.sqrt(var_diff)

    if sd_diff == 0:
        return 0.0

    return mean_diff / sd_diff


yes_variants = ["Yes", " Yes", "yes", " yes", "YES", " YES"]
no_variants = ["No", " No", "no", " no", "NO", " NO"]

# -----------------------------
# Containers
# -----------------------------

p_yes_base = []
p_yes_rel = []
p_yes_nonrel = []
p_yes_remove_random_nonrel = []

yes_entropy_base = []
yes_entropy_rel = []
yes_entropy_nonrel = []
yes_entropy_remove_random_nonrel = []

no_entropy_base = []
no_entropy_rel = []
no_entropy_nonrel = []
no_entropy_remove_random_nonrel = []

binary_entropy_base = []
binary_entropy_rel = []
binary_entropy_nonrel = []
binary_entropy_remove_random_nonrel = []

log_odds_yes_base = []
log_odds_yes_rel = []
log_odds_yes_nonrel = []
log_odds_yes_remove_random_nonrel = []

yes_rate_base = []
yes_rate_rel = []
yes_rate_nonrel = []
yes_rate_remove_random_nonrel = []

final_doclen_base = []
final_doclen_rel = []
final_doclen_nonrel = []
final_doclen_remove_random_nonrel = []


# -----------------------------
# Main loop
# -----------------------------
with open(output_file) as f:
    error_max_token_count = 0
    for line in f:
        obj = json.loads(line)

        out_base = yes_no_probs_and_entropy(
            obj["logits_yes_base"], obj["logits_no_base"]
        )
        out_rel = yes_no_probs_and_entropy(
            obj["logits_yes_rel"], obj["logits_no_rel"]
        )

        out_nonrel = yes_no_probs_and_entropy(
            obj["logits_yes_nonrel"], obj["logits_no_nonrel"]
        )
        # out_rrn = yes_no_probs_and_entropy(
        #     obj["logits_yes_remove_random_nonrel"],
        #     obj["logits_no_remove_random_nonrel"],
        # )

        # ---- p_yes ----
        p_yes_base.append(out_base["p_yes"])
        # for DEBUG purpose:
        print(f"p_no: {out_base['p_no']}")
        p_yes_rel.append(out_rel["p_yes"])
        p_yes_nonrel.append(out_nonrel["p_yes"])
        # p_yes_remove_random_nonrel.append(out_rrn["p_yes"])

        # ---- entropies ----
        yes_entropy_base.append(out_base["yes_entropy"])
        yes_entropy_nonrel.append(out_nonrel["yes_entropy"])
        # yes_entropy_remove_random_nonrel.append(out_rrn["yes_entropy"])

        no_entropy_base.append(out_base["no_entropy"])
        no_entropy_nonrel.append(out_nonrel["no_entropy"])
        # no_entropy_remove_random_nonrel.append(out_rrn["no_entropy"])

        binary_entropy_base.append(out_base["binary_entropy"])
        binary_entropy_nonrel.append(out_nonrel["binary_entropy"])
        # binary_entropy_remove_random_nonrel.append(out_rrn["binary_entropy"])

        # ---- log-odds ----
        log_odds_yes_base.append(out_base["log_odds_yes"])
        log_odds_yes_rel.append(out_rel["log_odds_yes"])
        log_odds_yes_nonrel.append(out_nonrel["log_odds_yes"])
        # log_odds_yes_remove_random_nonrel.append(out_rrn["log_odds_yes"])

        # ---- yes rate (argmax decision) ----
        yes_rate_base.append(obj["max_token_base"] in yes_variants)
        yes_rate_nonrel.append(obj["max_token_nonrel"] in yes_variants)
        # yes_rate_remove_random_nonrel.append(
        #     obj["max_token_remove_random_nonrel"] in yes_variants
        # )

        # ----- final_doclens ------
        final_doclen_base.append(obj["final_doclen_base"])
        final_doclen_nonrel.append(obj["final_doclen_nonrel"])
        # final_doclen_remove_random_nonrel.append(obj["final_doclen_remove_random_nonrel"])

        if obj["max_token_base"] not in yes_variants + no_variants:
            error_max_token_count += 1


print("No. of cases first token is not yes or no:", error_max_token_count)


print("Total number of entries:", len(p_yes_base))


def yes_rate(xs):
    return sum(xs) / len(xs) if len(xs) > 0 else float("nan")


def mean(xs):
    return sum(xs) / len(xs) if len(xs) > 0 else float("nan")


def stddev(xs):
    if len(xs) < 2:
        return float("nan")
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


yes_rate_base_val = yes_rate(yes_rate_base)
yes_rate_nonrel_val = yes_rate(yes_rate_nonrel)
# yes_rate_rrn_val = yes_rate(yes_rate_remove_random_nonrel)


# -----------------------------
# Reporting
# -----------------------------
def report(name, base, other):
    d = cohens_d_paired(base, other)
    print(f"{name:<40}: {d:.4f}")


stats = {
    "p_yes": {
        "base": (mean(p_yes_base), stddev(p_yes_base)),
        "rel": (mean(p_yes_rel), stddev(p_yes_rel)),
        "nonrel": (mean(p_yes_nonrel), stddev(p_yes_nonrel)),
        # "rrn": (mean(p_yes_remove_random_nonrel), stddev(p_yes_remove_random_nonrel)),
    },
   "yes_entropy": {
        "base": (mean(yes_entropy_base), stddev(yes_entropy_base)),
        "rel": (mean(yes_entropy_rel), stddev(yes_entropy_rel)),
        "nonrel": (mean(yes_entropy_nonrel), stddev(yes_entropy_nonrel)),
        # "rrn": (
        #     mean(yes_entropy_remove_random_nonrel),
        #     stddev(yes_entropy_remove_random_nonrel),
        # ),
    },
    "no_entropy": {
        "base": (mean(no_entropy_base), stddev(no_entropy_base)),
        "rel": (mean(no_entropy_rel), stddev(no_entropy_rel)),
        "nonrel": (mean(no_entropy_nonrel), stddev(no_entropy_nonrel)),
        # "rrn": (
        #     mean(no_entropy_remove_random_nonrel),
        #     stddev(no_entropy_remove_random_nonrel),
        # ),
    },
    "binary_entropy": {
        "base": (mean(binary_entropy_base), stddev(binary_entropy_base)),
        "rel": (mean(binary_entropy_rel), stddev(binary_entropy_rel)),
        "nonrel": (mean(binary_entropy_nonrel), stddev(binary_entropy_nonrel)),
        # "rrn": (
        #     mean(binary_entropy_remove_random_nonrel),
        #     stddev(binary_entropy_remove_random_nonrel),
        # ),
    },
    "log_odds_yes": {
        "base": (mean(log_odds_yes_base), stddev(log_odds_yes_base)),
        "rel": (mean(log_odds_yes_rel), stddev(log_odds_yes_rel)),
        "nonrel": (mean(log_odds_yes_nonrel), stddev(log_odds_yes_nonrel)),
        # "rrn": (
        #     mean(log_odds_yes_remove_random_nonrel),
        #     stddev(log_odds_yes_remove_random_nonrel),
        # ),
    },
}


print("\nMeans ± StdDev\n" + "-" * 70)

# diff_doclen = [x - y for x, y in zip(final_doclen_nonrel, final_doclen_remove_random_nonrel)]
# diff_doclen_prop = [(x - y)/z for x, y, z in zip(final_doclen_nonrel, final_doclen_remove_random_nonrel, final_doclen_base)]
# print(f"doclen_nonrel - doclen_remove_random_nonrel: {mean(diff_doclen):.3f} ±  {stddev(diff_doclen):.3f}, max: {max(diff_doclen)}, min: {min(diff_doclen)}")
# print(f"doclen_nonrel_prop - doclen_remove_random_nonrel_prop: {mean(diff_doclen_prop):.3f} ±  {stddev(diff_doclen_prop):.3f}, max: {max(diff_doclen_prop)}, min: {min(diff_doclen_prop)}")

for k, v in stats.items():
    b_m, b_s = v["base"]
    rel_m, rel_s = v["rel"]
    n_m, n_s = v["nonrel"]
    # r_m, r_s = v["rrn"]

    print(
        f"{k:<20} | "
        f"base: {b_m:.4f} ± {b_s:.4f} | "
        f"rel: {rel_m:.4f} ± {rel_s:.4f} | "
        f"nonrel: {n_m:.4f} ± {n_s:.4f} | "
        # f"remove_random_nonrel: {r_m:.4f} ± {r_s:.4f}"
    )


print("\nCohen's d (paired)\n" + "-" * 55)

report("p_yes base vs nonrel", p_yes_base, p_yes_nonrel)
# report("p_yes base vs remove_random_nonrel", p_yes_base, p_yes_remove_random_nonrel)

report("yes_entropy base vs nonrel", yes_entropy_base, yes_entropy_nonrel)
# report(
#     "yes_entropy base vs remove_random_nonrel",
#     yes_entropy_base,
#     yes_entropy_remove_random_nonrel,
# )

# report("no_entropy base vs nonrel", no_entropy_base, no_entropy_nonrel)
# report(
#     "no_entropy base vs remove_random_nonrel",
#     no_entropy_base,
#     no_entropy_remove_random_nonrel,
# )

report("binary_entropy base vs nonrel", binary_entropy_base, binary_entropy_nonrel)
# report(
#     "binary_entropy base vs remove_random_nonrel",
#     binary_entropy_base,
#     binary_entropy_remove_random_nonrel,
# )

report("log_odds_yes base vs nonrel", log_odds_yes_base, log_odds_yes_nonrel)
# report(
#     "log_odds_yes base vs remove_random_nonrel",
#     log_odds_yes_base,
#     log_odds_yes_remove_random_nonrel,
# )

print("\nYes rates (argmax decision)\n" + "-" * 55)
print(f"base                      : {yes_rate_base_val:.4f}")
# print(f"nonrel                    : {yes_rate_nonrel_val:.4f}")
# print(f"remove_random_nonrel      : {yes_rate_rrn_val:.4f}")
 
