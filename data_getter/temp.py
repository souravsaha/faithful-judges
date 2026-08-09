import pandas as pd

year = "2010"

df1 = pd.read_csv(
    f"./results/metric-op/llama31_I/{year}/metric-op-all-new-first-six",
    delimiter="\t",
)
df2 = pd.read_csv(
    f"./results/metric-op/llama31_I/{year}/metric-op-all-new-middle-six",
    delimiter="\t",
)
df3 = pd.read_csv(
    f"./results/metric-op/llama31_I/{year}/metric-op-all-new-last-six",
    delimiter="\t",
)

df1["rel_chunk_prop"] = df1["rel-chunk-len"] / df1.doclen
df2["rel_chunk_prop"] = df2["rel-chunk-len"] / df2.doclen
df3["rel_chunk_prop"] = df3["rel-chunk-len"] / df3.doclen

merged = (
    df1[["qid", "docid", "doclen", "rel-chunk-len", "rel_chunk_prop", "precision"]]
    .rename(columns={"precision": "p1"})
    .merge(
        df2[
            ["qid", "docid", "doclen", "rel-chunk-len", "rel_chunk_prop", "precision"]
        ].rename(columns={"precision": "p2"}),
        on=["qid", "docid"],
    )
    .merge(
        df3[
            ["qid", "docid", "doclen", "rel-chunk-len", "rel_chunk_prop", "precision"]
        ].rename(columns={"precision": "p3"}),
        on=["qid", "docid"],
    )
)

merged["max_precision"] = merged[["p1", "p2", "p3"]].max(axis=1)

result = (
    merged[
        ["qid", "docid", "rel-chunk-len", "doclen", "rel_chunk_prop", "max_precision"]
    ]
    .sort_values(by="max_precision")
    .reset_index(drop=True)
).rename(columns={"rel-chunk-len": "rel_chunk_len"})

result.to_csv(f"./rel_q_d_pairs_{year}.tsv", index=False, sep="\t")
