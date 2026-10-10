This paper is under review at ECIR 2027, please do not share the code. 

# INEX 2009/2010 LLM Relevance Labeling Pipeline

This repository contains a pipeline for generating LLM-based sentence/document relevance labels and using them for document-level prediction and analysis. It works on the **INEX 2009 and INEX 2010 collections**.

> The example commands below use the INEX 2009 files (`inex-09`). To run on INEX 2010, point the dataset, topics, qrels, and document arguments to the corresponding 2010 files.

## Prompts

- **Prompt used in Section 3.1 (Rationale extraction):**
  [`prompts/segment_level_prompt.pdf`](prompts/segment_level_prompt.pdf)
- **Prompt used in Section 3.3 (Relevance prediction):**
  [`prompts/relevance_prediction_prompt.pdf`](prompts/relevance_prediction_prompt.pdf)

## Token usage 

On average, our rationale extraction prompts reduce the number of LLM-generated tokens by 6-7x compared to prior work. For example, the exact numbers for four different LLM families are shown below.

### INEX 2009

| Model | Tokens | Ratio (8192 / Tokens) |
| :--- | :---: | :---: |
| Mistral-7B | 1,333.01 | 6.15 |
| Llama | 1,130.92 | 7.24 |
| Qwen | 1,245.18 | 6.58 |
| gpt-oss-20B | 1,130.92 | 7.24 |

### INEX 2010

| Model | Tokens | Ratio (8192 / Tokens) |
| :--- | :---: | :---: |
| Mistral-7B | 1,361.60 | 6.02 |
| Llama | 1,152.49 | 7.11 |
| Qwen  | 1,272.18 | 6.44 |
| gpt-oss-20B | 1,152.49 | 7.11 |


## Pipeline Overview

```
Step 1: new_prompt_builder_combined.py       -> build prompt and produce LLM-generated ratinales
   |
Step 2: parse-results-for-inex.py            -> parse Gemini batch output (optional)
   |
Step 3: doc_level_predict_all_async.py       -> produce judgement for D, D-E_{L}, and D-E_{H}
   |
Step 4: analyze_yes_no.py                    -> analyze judge logits or yes/ no.
```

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

- gemini-3.1-flash-lite (supports batch mode, see Steps 1 and 2)
- deepseek-v4.1-flash

---

## Prerequisites

- Python 3.8+
- Access to the required data files for the collection you are running (INEX 2009 or 2010):
  - Topics file (e.g. `2009-topics.xml`)
  - Qrels file (e.g. `inex2009.qrels`)
  - Relevant documents folder (e.g. `inex-09-rel-docs/`)
- API credentials for the models you plan to use (e.g. Gemini API key for Step 1/2, and access to the model serving `gpt-oss-20b` for Step 3).

> Paths in the examples below are relative to the script directory. Adjust them to match your local setup.

---

## Step 1 — Build Prompts / Batch Requests

Generates and produce LLM-generated ratinales for each query–document pair and writes them in a format ready for submission to the LLM.

For Gemini, requests are prepared for **batch mode**, which is submitted in bulk to reduce LLM usage cost.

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
| `--dataset` | Dataset to process (e.g. `inex-09`). |
| `--output_path` | Directory where the generated batch request files are saved. |
| `--query_path` | Path to the topics/queries XML file. |
| `--qrel_path` | Path to the relevance judgments (qrels) file. |
| `--doc_path` | Directory containing the relevant documents. |
| `--prompt_type` | Prompting strategy (e.g. `zero-shot`). |
| `--model_type` | Target model (e.g. `gemini-3.1-flash-lite`). |

### Next action

Submit the generated batch request file(s) to the Gemini Batch API. Once the job completes, download the result file (e.g. `batch_output.jsonl`) and continue to Step 2.

---

## Step 2 — Parse Batch Results *(Optional)*

> **Only required for Gemini-3.1-flash-lite batch mode.** If you query the model directly (non-batch), skip this step.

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
| `--output_path_for_llama` | **TODO** — output location for the Llama-formatted results. |
| `--query_path` | Path to the topics/queries XML file. |
| `--doc_path` | Directory containing the relevant documents. |
| `--batch_op` | Path to the raw Gemini batch output file (`.jsonl`). |
| `--output_path` | Directory where the parsed results are written. |
| `--model` | Model family that produced the batch output (`gemini`). |

---

## Step 3 — Document-Level Prediction

Runs asynchronous document-level prediction using the LLM-generated sentence labels.

```bash
python3 doc_level_predict_all_async.py \
    --dataset inex-09 \
    --query_path /path/to/queries.xml \
    --qrel_path /path/to/qrels.txt \
    --doc_path /path/to/docs \
    --output_path outputs/inex-09 \
    --prompt_type variation1 \
    --model_type gpt-oss-20b \
    --llm_generated_output outputs/llm_sentence_labels.jsonl
```

### Arguments

| Argument | Description |
|----------|-------------|
| `--dataset` | Dataset to process (e.g. `inex-09`). |
| `--query_path` | Path to the topics/queries XML file. |
| `--qrel_path` | Path to the relevance judgments (qrels) file. |
| `--doc_path` | Directory containing the documents. |
| `--output_path` | Directory where predictions are saved. |
| `--prompt_type` | Prompt variant to use (e.g. `variation1`). |
| `--model_type` | Model used for prediction (e.g. `gpt-oss-20b`). |
| `--llm_generated_output` | Path to the LLM-generated sentence labels (`.jsonl`). **This file is generated from Step 1.** |

> **Note:** `--llm_generated_output outputs/llm_sentence_labels.jsonl` is the file you generate from Step 1.

---

## Step 4 — Analyze Yes/No Judgments

Analyzes the judge's yes/no outputs using the logits files produced by the previous step.

```bash
python3 analyze_yes_no.py <judge_logits_*.jsonl>
```

### Arguments

| Argument | Description |
|----------|-------------|
| `<judge_logits_*.jsonl>` | One or more judge logits files (`.jsonl`). A glob pattern such as `judge_logits_*.jsonl` can be used to analyze multiple files. |

---

## Notes

- **Cost saving:** Gemini batch mode is used to reduce LLM usage cost; results are returned asynchronously, so Step 2 is needed to parse them.
- **TODO:** Define and document the `--output_path_for_llama` argument in Step 2.
- Replace the placeholder paths in Step 3 (`/path/to/...`) with your actual data locations.
