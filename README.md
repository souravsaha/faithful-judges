# INEX 2009/2010: Faithfulness of LLMs-as-a-Judge

This paper has been accepted to ECIR 2027 in the full papers track for presentation. More details about the paper is coming soon.  

This repository contains a pipeline for generating LLM-based rationales (segment- or sentence-level relevance labels) and using them for document-level relevance prediction and faithfulness analysis. It works on the **INEX 2009 and INEX 2010 collections**.

> The example commands below use the INEX 2009 files (`inex-09`). To run on INEX 2010, point the dataset, topics, qrels, and document arguments to the corresponding 2010 files.

**Terminology.** In this README, *rationales*, *segment-level predictions*, and *sentence labels* all refer to the output of Step 1 (Section 3.1 of the paper).

---

## Contents

- [Prompts](#prompts)
- [Supported Models](#supported-models)
- [Prerequisites](#prerequisites)
- [Pipeline Overview](#pipeline-overview)
- [Step 1: Generate Segment-Level Rationales](#step-1--generate-segment-level-rationales)
- [Step 2: Parse Batch Results (Optional)](#step-2--parse-batch-results-optional)
- [Step 3: Document-Level Prediction](#step-3--document-level-prediction)
- [Step 4: Analyze Yes/No Judgments](#step-4--analyze-yesno-judgments)
- [Analysis: Document Length (RQ3)](#analysis-document-length-rq3)
- [Analysis: Faithfulness Gap (RQ4)](#analysis-faithfulness-gap-rq4)
- [Token Usage](#token-usage)
- [Notes](#notes)

---

## Prompts

- **Section 3.1 (Rationale extraction):** [`prompts/segment_level_prompt.pdf`](prompts/segment_level_prompt.pdf)
- **Section 3.3 (Relevance prediction):** [`prompts/relevance_prediction_prompt.pdf`](prompts/relevance_prediction_prompt.pdf)

---

## Supported Models

**Open-weight models**

- Llama-3.1-8B-Instruct
- Qwen-3-8B
- Mistral-7B-Instruct-v0.3
- Qwen-2.5-72B-Instruct
- Llama-3.3-70B-Instruct
- GPT-OSS-20B

**API-based models**

- `gemini-3.1-flash-lite` (supports batch mode; see Steps 1-2)
- `deepseek-v4-flash`

---

## Prerequisites

- Python 3.8+
- The data files for the collection you are running (INEX 2009 or 2010):
  - Topics file (e.g., `2009-topics.xml`)
  - Qrels file (e.g., `inex2009.qrels`)
  - Relevant documents folder (e.g., `inex-09-rel-docs/`). We use the judged relevant documents, parse them with libxml, and store the raw text contents in this folder.
- API credentials for the models you plan to use:
  - a Gemini API key to submit the batch job generated in Step 1, and
  - access to a server for `gpt-oss-20b` for Step 3.

> Paths in the examples below are relative to the script directory. Adjust them to match your local setup.

---

## Pipeline Overview

```
Step 1: new_prompt_builder_combined.py   -> build prompts and generate segment-level rationales (Section 3.1)
   |
Step 2: parse-results-for-inex.py        -> parse Gemini batch output (optional; Gemini runs in batch mode)
   |
Step 3: doc_level_predict_all_async.py   -> judge D, D-E_L, and D-E_H (rationale erasure, Section 3.2)
   |
Step 4: analyze_yes_no.py                -> analyze judge logits or yes/no outputs

Analysis scripts:
  plot.py                                -> document-length analysis (RQ3)
  analyze_faithfulness_gap.py            -> faithfulness gap (RQ4; Sections 3.4, 3.5, 5.4)
```

---

## Step 1 — Generate Segment-Level Rationales

Generates LLM-based rationales for each query-document pair and writes them in a format ready for submission to the LLM.

For Gemini, requests are prepared for **batch mode**, which is submitted in bulk to reduce cost.

```bash
python3 new_prompt_builder_combined.py \
    --dataset inex-09 \
    --output_path ../new-experiments-output/gemini-batch-req-09 \
    --query_path ../../llms-as-judges/data/2009-topics.xml \
    --qrel_path ../../llms-as-judges/data/inex2009.qrels \
    --doc_path ../../llms-as-judges/data/inex-09-rel-docs/ \
    --prompt_type zero-shot \
    --model_type gemini-3.1-flash-lite
```

### Arguments

| Argument | Description |
|----------|-------------|
| `--dataset` | Dataset to process (e.g., `inex-09`). |
| `--output_path` | Directory where the generated batch request files are saved. |
| `--query_path` | Path to the topics/queries XML file. |
| `--qrel_path` | Path to the relevance judgments (qrels) file. |
| `--doc_path` | Directory containing the relevant documents. |
| `--prompt_type` | Prompting strategy (e.g., `zero-shot`). |
| `--model_type` | Target model (e.g., `gemini-3.1-flash-lite`). |

### Next action

Submit the generated batch request file(s) to the Gemini Batch API. Once the job completes, download the result file (e.g., `batch_output.jsonl`) and continue to Step 2.

---

## Step 2 — Parse Batch Results (Optional)

> **Only required for `gemini-3.1-flash-lite` in batch mode.** If you query the model directly (non-batch), skip this step.

Parses the raw batch output returned by the Gemini Batch API into the structured format used by the rest of the pipeline.

```bash
python3 parse-results-for-inex.py \
    --output_path_for_llama [TODO] \
    --query_path ../../llms-as-judges/data/2009-topics.xml \
    --doc_path ../../llms-as-judges/data/inex-09-rel-docs \
    --batch_op outputs/batch_output.jsonl \
    --output_path outputs/ \
    --model gemini
```

### Arguments

| Argument | Description |
|----------|-------------|
| `--output_path_for_llama` | **TODO:** output location for the Llama-formatted results. |
| `--query_path` | Path to the topics/queries XML file. |
| `--doc_path` | Directory containing the relevant documents. |
| `--batch_op` | Path to the raw Gemini batch output file (`.jsonl`). |
| `--output_path` | Directory where the parsed results are written. |
| `--model` | Model family that produced the batch output (`gemini`). |

---

## Step 3 — Document-Level Prediction

Runs asynchronous document-level prediction using the LLM-generated rationales from Step 1.

```bash
python3 doc_level_predict_all_async.py \
    --dataset inex-09 \
    --query_path ../../llms-as-judges/data/2009-topics.xml \
    --qrel_path ../../llms-as-judges/data/inex2009.qrels \
    --doc_path ../../llms-as-judges/data/inex-09-rel-docs/ \
    --output_path outputs/inex-09 \
    --prompt_type variation1 \
    --model_type gpt-oss-20b \
    --llm_generated_output outputs/llm_sentence_labels.jsonl
```

### Arguments

| Argument | Description |
|----------|-------------|
| `--dataset` | Dataset to process (e.g., `inex-09`). |
| `--query_path` | Path to the topics/queries XML file. |
| `--qrel_path` | Path to the relevance judgments (qrels) file. |
| `--doc_path` | Directory containing the documents. |
| `--output_path` | Directory where predictions are saved. |
| `--prompt_type` | Prompt variant to use (e.g., `variation1`). |
| `--model_type` | Model used for prediction (e.g., `gpt-oss-20b`). |
| `--llm_generated_output` | Path to the LLM-generated rationales (`.jsonl`), i.e., the file produced by Step 1 (or Step 2 for Gemini batch mode). |

---

## Step 4 — Analyze Yes/No Judgments

Analyzes the judge's yes/no outputs using the logits files produced by Step 3.

```bash
python3 analyze_yes_no.py <judge_logits_*.jsonl>
```

### Arguments

| Argument | Description |
|----------|-------------|
| `<judge_logits_*.jsonl>` | judged logits file (`.jsonl`).  |

---

## Analysis: Document Length (RQ3)

To analyze RQ3, use `plot.py`. It expects the experiment outputs as a CSV file. Our outputs are included in the `data/` folder:

- `faithfulness_experiment - inex-09-plot-data.csv` (INEX 2009)
- `faithfulness_experiment - inex-10-plot-data.csv` (INEX 2010)

Run with `python3 plot.py` 
---

## Analysis: Faithfulness Gap (RQ4)

To compute the faithfulness gap measures, run:

```bash
python3 analyze_faithfulness_gap.py <judge_logits_*.jsonl>
```

This reproduces the RQ4 results. See Sections 3.4, 3.5, and 5.4 of the paper.

---

## Token Usage

On average, our rationale extraction prompts reduce the number of LLM-generated tokens by 6-7x compared to prior work. The ratio is computed as 8192 divided by the average number of generated tokens. We used 8192 as a baseline as the generated token was used in the prior work.

Below Tables report the exact numbers for four open-weight model families. A similar reduction is observed for `gemini-3.1-flash-lite` and `deepseek-v4-flash`, with ratios of up to 6.1455 and 7.2437, respectively, on INEX 2009, and 6.0165 and 7.1080, respectively, on INEX 2010.

### INEX 2009

| Model | Est. Output Tokens | Ratio (8192 / Tokens) |
| :--- | :---: | :---: |
| Mistral-7B | 1,333.01 | 6.15 |
| Llama | 1,130.92 | 7.24 |
| Qwen | 1,245.18 | 6.58 |
| gpt-oss-20B | 1,130.92 | 7.24 |

### INEX 2010

| Model | Est. Output Tokens | Ratio (8192 / Tokens) |
| :--- | :---: | :---: |
| Mistral-7B | 1,361.60 | 6.02 |
| Llama | 1,152.49 | 7.11 |
| Qwen | 1,272.18 | 6.44 |
| gpt-oss-20B | 1,152.49 | 7.11 |

---

## Notes

- **TODO:** Define and document the `--output_path_for_llama` argument in Step 2.
- Replace the paths in the Step 1-3 examples with your actual data locations.
