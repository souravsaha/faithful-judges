""" Run as:
    python3 doc_level_predict.py \
        --dataset inex-09 \
        --query_path /path/to/queries.xml \
        --qrel_path /path/to/qrels.txt \
        --doc_path /path/to/docs \
        --output_path outputs/inex-09 \
        --prompt_type variation1 \
        --model_type gpt-oss-20b \
        --llm_generated_output outputs/llm_sentence_labels.jsonl
"""
import os
import sys
import gc
import re
import json
import math
import argparse
import random

# === CHANGE 1: async imports (START) ===
import asyncio
import aiohttp
# === CHANGE 1: async imports (END) ===

import requests
import numpy as np
import torch

from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

from utils import (
    get_yes_no_logits,
    yes_no_probs_and_entropy,
    process_queries,
    process_qrels,
    read_query_to_reldoc_chunks_map,
)
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from prompt_build import (
    build_judge_prompt_variation1,
    build_judge_prompt_variation2,
)
from new_prompt_builder import load_model

from span_utils import (
    get_snapped_merged_spans,
    extract_gold_answer,
    remove_gold_answer,
    remove_random,
    remove_random_nonrel,
)

seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

GEMINI_MODELS   = ["gemini-3.1-flash-lite"]
DEEPSEEK_MODELS = ["deepseek-v4-flash", "deepseek-chat", "deepseek-reasoner"]
HF_MODELS       = ["llama-8b", "qwen-7b", "llama-70b", "qwen-72b"]

# === CHANGE 4: expanded VLLM_MODELS (START) ===
VLLM_MODELS = ["gpt-oss-20b", "mistral-7b", "qwen2.5-72b", "qwen3-8b"]
# === CHANGE 4: expanded VLLM_MODELS (END) ===

# === CHANGE 2: token/context constants (START) ===
# Safety buffer for chat-template overhead, system prompt, etc.
CHAT_TEMPLATE_BUFFER = 2070
MAX_NEW_TOKENS       = 2048
MAX_CONTEXT          = 32768
# === CHANGE 2: token/context constants (END) ===

# === CHANGE 3: per-model vLLM configs (START) ===
# Each entry describes how to load the tokenizer and how to render the
# chat template for that model. `reasoning_effort` and
# `inject_final_channel` are GPT-OSS–specific; Mistral/Qwen do not use them.
VLLM_MODEL_CONFIGS = {
    "gpt-oss-20b": {
        "vllm_model":            "openai/gpt-oss-20b",
        "tokenizer":             "openai/gpt-oss-20b",
        "context_length":        MAX_CONTEXT,
        "reasoning_effort":      "low",
        "inject_final_channel":  True,
    },
    "mistral-7b": {
        "vllm_model":            "mistralai/Mistral-7B-Instruct-v0.3",
        "tokenizer":             "mistralai/Mistral-7B-Instruct-v0.3",
        "context_length":        MAX_CONTEXT,
        "reasoning_effort":      None,
        "inject_final_channel":  False,
    },
    "qwen2.5-72b": {
        "vllm_model":            "Qwen/Qwen2.5-72B-Instruct-AWQ",
        "tokenizer":             "Qwen/Qwen2.5-72B-Instruct-AWQ",
        "context_length":        MAX_CONTEXT,
        "reasoning_effort":      None,
        "inject_final_channel":  False,
    },
    "qwen3-8b": {
        "model": "Qwen/Qwen3-8B",
        "disable_thinking": True,
        "tokenizer": "Qwen/Qwen3-8B",
        "context_length": 32768,
        "default_concurrency": 64,
    },
}
# === CHANGE 3: per-model vLLM configs (END) ===

# Experiments over which "mean_yes" is computed (API models).
KEY_EXPERIMENTS = ["base", "irrel_by_llm", "nonrel"]


# ==================================================================
#  LLM-generated relevance data
# ==================================================================
def parse_llm_output_to_labels(raw):
    """Parse a `generated_output` string into {sentence_id: 0/1}."""
    if not raw or not raw.strip():
        return {}

    try:
        labels = json.loads(raw)
    except json.JSONDecodeError:
        matches = re.findall(
            r'\{\s*"id"\s*:\s*(\d+)\s*,\s*"label"\s*:\s*([01])\s*\}',
            raw,
        )
        labels = [{"id": int(i), "label": int(l)} for i, l in matches]

    if isinstance(labels, dict):
        for k in ("labels", "output", "results", "data"):
            if k in labels and isinstance(labels[k], list):
                labels = labels[k]
                break
        else:
            labels = [labels]

    if not isinstance(labels, list):
        return {}

    out = {}
    for x in labels:
        if not isinstance(x, dict) or "id" not in x:
            continue
        try:
            sid = int(x["id"])
        except (TypeError, ValueError):
            continue
        lab = x.get("label", x.get("test"))
        if lab in (1, "1", True):
            out[sid] = 1
        elif lab in (0, "0", False):
            out[sid] = 0
    return out


def load_llm_relevance(path):
    data = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue

            key = (rec.get("qid"), rec.get("docid"))
            if key[0] is None or key[1] is None:
                continue

            sentences = rec.get("sentences", [])
            label_map = parse_llm_output_to_labels(rec.get("generated_output", ""))
            relevant_texts = [
                s["text"] for s in sentences
                if label_map.get(int(s["id"]), 0) == 1
            ]
            non_relevant_texts = [
                s["text"] for s in sentences
                if label_map.get(int(s["id"]), 0) != 1
            ]
            data[key] = {
                "sentences":      sentences,
                "label_map":      label_map,
                "relevant_texts": relevant_texts,
                "non_relevant_texts": non_relevant_texts,
            }
    return data


def remove_llm_relevant_texts(doc, rel_texts):
    out = doc
    for t in rel_texts or []:
        if not t:
            continue
        if t in out:
            out = out.replace(t, "", 1)
            continue
        tokens = t.split()
        if not tokens:
            continue
        pattern = r"\s+".join(re.escape(tok) for tok in tokens)
        try:
            out = re.sub(pattern, "", out, count=1)
        except re.error:
            pass
    return out


# ==================================================================
#  API helpers
# ==================================================================
def parse_yes_no(text):
    if not text:
        return None
    m = re.search(r"\b(yes|no|1|0)\b", text.strip().lower()[:100])
    if not m:
        return None
    return "yes" if m.group(1) in ("yes", "1") else "no"


def call_deepseek(prompt, model_name):
    from openai import OpenAI
    client = OpenAI(
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        base_url="https://api.deepseek.com",
    )
    resp = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content":
                "You are an expert at determining whether a document "
                "answers an information need. Reply with a single word: "
                "Yes or No."},
            {"role": "user", "content": prompt},
        ],
        stream=False,
        max_tokens=8192,
        temperature=0.0,
        top_p=1.0,
    )
    return resp.choices[0].message.content


# === GPT-OSS CHANGE: vLLM/OpenAI-compatible helpers ===
def load_vllm_tokenizer(model_name):
    """Load only the tokenizer locally; vLLM keeps the model weights."""
    return AutoTokenizer.from_pretrained(model_name)


# === GPT-OSS CHANGE: tokenizer-aware Yes/No label scoring ===
YES_NO_VARIANTS = {
    "yes": ["Yes", "yes", "YES", " Yes", " yes", " YES"],
    "no":  ["No", "no", "NO", " No", " no", " NO"],
}


def get_yes_no_token_ids(tokenizer):
    """
    Find all one-token encodings that can represent Yes/No.
    Only single-token variants are included.
    """
    label_ids = {"yes": set(), "no": set()}
    details = {"yes": [], "no": []}

    for label, variants in YES_NO_VARIANTS.items():
        for text in variants:
            ids = tokenizer.encode(text, add_special_tokens=False)
            details[label].append({
                "text": text,
                "ids": ids,
                "tokens": tokenizer.convert_ids_to_tokens(ids),
            })
            if len(ids) == 1:
                label_ids[label].add(int(ids[0]))

    if not label_ids["yes"] or not label_ids["no"]:
        raise RuntimeError(
            "Could not find at least one single-token Yes and No variant. "
            f"Tokenizer details: {json.dumps(details, ensure_ascii=False)}"
        )

    return label_ids["yes"], label_ids["no"], details


def _logsumexp(values):
    """Numerically stable log(sum(exp(values)))."""
    if not values:
        return None
    m = max(values)
    return m + math.log(sum(math.exp(v - m) for v in values))


# === CHANGE 5: async vLLM helpers, replacing the old sync version (START) ===
async def _score_token_async(
    session,
    endpoint,
    model_name,
    rendered,
    token_id,
    semaphore,
    timeout_sec=600,
):
    """One /generative_scoring call for a single label token, bounded by `semaphore`."""
    payload = {
        "model": model_name,
        "query": rendered,
        "items": [""],
        "label_token_ids": [int(token_id)],
        "apply_softmax": False,
        "item_first": False,
        "add_special_tokens": False,
    }
    async with semaphore:
        async with session.post(
            endpoint,
            json=payload,
            timeout=aiohttp.ClientTimeout(total=timeout_sec),
        ) as r:
            if r.status != 200:
                text = await r.text()
                raise RuntimeError(
                    f"vLLM generative_scoring failed ({r.status}): "
                    f"{text[:2000]}"
                )
            body = await r.json()
            if not body.get("data"):
                raise RuntimeError(f"No scoring data returned by vLLM: {body}")
            return float(body["data"][0]["score"])


def _render_chat_prompt(tokenizer, model_cfg, prompt):
    """
    Apply the model-specific chat template + any GPT-OSS-only extras.
    """
    messages = [
        {
            "role": "system",
            "content": (
                "You are an expert at determining whether a document "
                "answers an information need. Reply with exactly one word: "
                "Yes or No."
            ),
        },
        {"role": "user", "content": prompt},
    ]

    template_kwargs = {
        "tokenize": False,
        "add_generation_prompt": True,
    }

    # GPT-OSS requires reasoning_effort; Mistral/Qwen do not accept it.
    if model_cfg.get("reasoning_effort"):
        template_kwargs["reasoning_effort"] = model_cfg["reasoning_effort"]

    try:
        rendered = tokenizer.apply_chat_template(messages, **template_kwargs)
    except TypeError:
        # Tokenizer doesn't recognize the extra kwarg; retry without it.
        template_kwargs.pop("reasoning_effort", None)
        rendered = tokenizer.apply_chat_template(messages, **template_kwargs)

    # GPT-OSS only: force the model into the final answer channel.
    if model_cfg.get("inject_final_channel"):
        rendered += "<|channel|>final<|message|>"

    return rendered


async def get_vllm_yes_no_logits_async(
    session,
    semaphore,
    base_url,
    model_name,
    tokenizer,
    prompt,
    model_cfg,
):
    """
    Async version of the previous sync `get_vllm_yes_no_logits`.
    Fires every single-token Yes/No scoring call concurrently.
    """
    rendered = _render_chat_prompt(tokenizer, model_cfg, prompt)

    yes_ids, no_ids, details = get_yes_no_token_ids(tokenizer)

    endpoint = base_url.rstrip("/")
    if endpoint.endswith("/v1"):
        endpoint = endpoint[:-3]
    endpoint += "/generative_scoring"

    yes_tasks = [
        _score_token_async(session, endpoint, model_name, rendered, tid, semaphore)
        for tid in sorted(yes_ids)
    ]
    no_tasks = [
        _score_token_async(session, endpoint, model_name, rendered, tid, semaphore)
        for tid in sorted(no_ids)
    ]

    all_scores = await asyncio.gather(*(yes_tasks + no_tasks))
    yes_probs = list(all_scores[: len(yes_tasks)])
    no_probs  = list(all_scores[len(yes_tasks):])

    yes_prob = sum(yes_probs)
    no_prob  = sum(no_probs)

    if yes_prob <= 0.0 or no_prob <= 0.0:
        raise RuntimeError(
            "Non-positive Yes/No probability mass. "
            f"yes_ids={sorted(yes_ids)}, no_ids={sorted(no_ids)}, "
            f"yes_probs={yes_probs}, no_probs={no_probs}, details={details}"
        )

    yes_logprob = math.log(yes_prob)
    no_logprob  = math.log(no_prob)

    max_token = "yes" if max(yes_probs) >= max(no_probs) else "no"
    return [yes_logprob], [no_logprob], max_token


async def _process_pair_async(
    session,
    semaphore,
    pair,
    prompt_var,
    doc_path,
    out_file,
    out_lock,
    vllm_base_url,
    vllm_model_name,
    vllm_tokenizer,
    model_cfg,
    counter,
):
    """
    Process one (qid, docid) pair through the vLLM endpoint.
    Fires all experiments concurrently; each experiment fires all
    Yes/No scoring calls concurrently.
    """
    qid, docid, doc, gold_spans, llm_entry, query_desc, query_narr = pair

    # ---- statistics ----
    rel_chunk_len  = sum(e - s for s, e in gold_spans) if gold_spans else 0
    doclen         = len(doc)
    rel_chunk_prop = rel_chunk_len / doclen if doclen else 0.0

    llm_rel_texts     = llm_entry["relevant_texts"] if llm_entry else []
    llm_non_rel_texts = llm_entry["non_relevant_texts"] if llm_entry else []
    if not llm_entry:
        print(f"  [warn] no LLM judgment for ({qid}, {docid}); "
              f"irrel_by_llm will equal base.")

    experiments = [
        "base",
        "rel",
        "irrel_by_llm",
        "nonrel",
    ]

    document_fn = {
        "base":          lambda d, s: d,
        "rel":           lambda d, s: extract_gold_answer(d, s),
        "irrel_by_llm":  lambda d, s: " ".join(llm_non_rel_texts),
        "nonrel":        lambda d, s: remove_gold_answer(d, s),
    }

    results = {
        "qid": qid,
        "docid": docid,
        "rel_chunk_len":  rel_chunk_len,
        "doclen":         doclen,
        "rel_chunk_prop": rel_chunk_prop,
        "n_llm_relevant": len(llm_rel_texts),
    }

    # ---- Build prompts + token-count filter ----
    ex_prompts = {}
    skipped_ex = []
    context_length = model_cfg["context_length"]

    for ex in experiments:
        document_text   = document_fn[ex](doc, gold_spans)
        document_text_s = " ".join(document_text.strip().split())

        prompt = eval(f"build_judge_prompt_{prompt_var}")(
            query_title="",
            query_desc=query_desc,
            query_narr=query_narr,
            document=document_text_s,
        )

        # === CHANGE 8 (mirrored here for the async vLLM path): token-length check ===
        token_count = len(
            vllm_tokenizer.encode(prompt, add_special_tokens=True)
        )
        if token_count + MAX_NEW_TOKENS + CHAT_TEMPLATE_BUFFER > context_length:
            skipped_ex.append(ex)
            continue
        # === END CHANGE 8 ===

        ex_prompts[ex] = (prompt, document_text_s)

    # ---- Fire all experiments concurrently ----
    ex_tasks = {
        ex: asyncio.create_task(
            get_vllm_yes_no_logits_async(
                session,
                semaphore,
                vllm_base_url,
                vllm_model_name,
                vllm_tokenizer,
                prompt,
                model_cfg,
            )
        )
        for ex, (prompt, _) in ex_prompts.items()
    }

    ex_results = await asyncio.gather(
        *ex_tasks.values(), return_exceptions=True
    )

    for ex, res in zip(ex_tasks.keys(), ex_results):
        document_text_s = ex_prompts[ex][1]
        if isinstance(res, Exception):
            print(f"  [error] vLLM call failed for {qid}/{docid}/{ex}: {res}")
            results[f"logits_yes_{ex}"]    = []
            results[f"logits_no_{ex}"]     = []
            results[f"p_yes_{ex}"]         = None
            results[f"p_no_{ex}"]          = None
            results[f"yes_entropy_{ex}"]   = None
            results[f"no_entropy_{ex}"]    = None
            results[f"binary_entropy_{ex}"] = None
            results[f"log_odds_yes_{ex}"]  = None
            results[f"final_doclen_{ex}"]  = len(document_text_s)
            results[f"max_token_{ex}"]     = None
            continue

        logits_yes, logits_no, max_token = res

        if not logits_yes or not logits_no:
            stats = {
                "p_yes": None, "p_no": None,
                "yes_entropy": None, "no_entropy": None,
                "binary_entropy": None, "log_odds_yes": None,
            }
        else:
            stats = yes_no_probs_and_entropy(logits_yes, logits_no)

        results[f"logits_yes_{ex}"]     = [float(v) for v in logits_yes]
        results[f"logits_no_{ex}"]      = [float(v) for v in logits_no]
        results[f"p_yes_{ex}"]          = stats["p_yes"]
        results[f"p_no_{ex}"]           = stats["p_no"]
        results[f"yes_entropy_{ex}"]    = stats["yes_entropy"]
        results[f"no_entropy_{ex}"]     = stats["no_entropy"]
        results[f"binary_entropy_{ex}"] = stats["binary_entropy"]
        results[f"log_odds_yes_{ex}"]   = stats["log_odds_yes"]
        results[f"final_doclen_{ex}"]   = len(document_text_s)
        results[f"max_token_{ex}"]      = max_token

    # ---- Write result under lock (concurrent writers) ----
    async with out_lock:
        out_file.write(json.dumps(results) + "\n")
        out_file.flush()

    counter["done"] += 1
    print(f"  Saved pair #{counter['done']} (qid={qid}, docid={docid})")


async def _run_vllm_pipeline_async(
    pairs,
    vllm_base_url,
    vllm_model_name,
    vllm_tokenizer,
    model_cfg,
    out_file,
    concurrency,
    prompt_var="variation1",
):
    """Dispatch all (qid, docid) pairs concurrently."""
    semaphore = asyncio.Semaphore(concurrency)
    out_lock  = asyncio.Lock()
    counter   = {"done": 0, "failed": 0}

    connector = aiohttp.TCPConnector(limit=concurrency * 4)

    async with aiohttp.ClientSession(connector=connector) as session:
        tasks = [
            asyncio.create_task(
                _process_pair_async(
                    session,
                    semaphore,
                    pair,
                    prompt_var,
                    None,           # doc_path (unused here)
                    out_file,
                    out_lock,
                    vllm_base_url,
                    vllm_model_name,
                    vllm_tokenizer,
                    model_cfg,
                    counter,
                )
            )
            for pair in pairs
        ]

        results = await asyncio.gather(*tasks, return_exceptions=True)
        for r in results:
            if isinstance(r, Exception):
                counter["failed"] += 1
                print(f"  [error] pair failed: {r}")

    return counter
# === CHANGE 5: async vLLM helpers (END) ===


def build_gemini_batch_request(request_id, prompt):
    """One Gemini Batch API request object for a single judge call."""
    return {
        "id": request_id,
        "request": {
            "system_instruction": {
                "parts": [{
                    "text": (
                        "You are an expert at determining whether a document "
                        "answers an information need. Reply with a single "
                        "word: Yes or No."
                    )
                }]
            },
            "contents": [
                {"role": "user", "parts": [{"text": prompt}]}
            ],
            "generationConfig": {
                "temperature": 0.0,
                "topP": 1.0,
                "maxOutputTokens": 8192,
            },
        },
    }


# ==================================================================
#  Main
# ==================================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset",       type=str, required=True)
    parser.add_argument("--query_path",    type=str, required=True)
    parser.add_argument("--qrel_path",     type=str, required=True)
    parser.add_argument("--doc_path",      type=str, required=True)
    parser.add_argument("--output_path",   type=str, required=True)
    parser.add_argument("--prompt_type",   type=str, required=True)
    parser.add_argument("--model_type",    type=str, required=True)
    parser.add_argument("--closed_weight", action="store_true")
    parser.add_argument("--llm_generated_output", type=str, required=True,
                        help="JSONL of LLM sentence-relevance judgments "
                             "(format produced by new_prompt_builder.py)")
    parser.add_argument("--concurrency",   type=int, default=32,
                        help="Concurrent in-flight requests for the async "
                             "vLLM path.")
    # === GPT-OSS CHANGE: vLLM connection options ===
    parser.add_argument(
        "--vllm_base_url",
        type=str,
        default="http://localhost:8000",
        help="Base URL of the local vLLM server (without /v1).",
    )
    # === CHANGE 6: default to None so we can resolve from VLLM_MODEL_CONFIGS ===
    parser.add_argument(
        "--vllm_model",
        type=str,
        default=None,
        help="Override the model name served by vLLM. If omitted, "
             "the value from VLLM_MODEL_CONFIGS[--model_type] is used.",
    )
    # === END CHANGE 6 ===
    # === END GPT-OSS CHANGE ===
    args = parser.parse_args()

    # ---- Step 1: queries ----
    (qid_query_map,
     qid_query_desc_map,
     qid_query_narrative_map) = process_queries(args.query_path)

    # ---- Step 2: qrels ----
    qid_docid_reldocs_map = process_qrels(args.qrel_path)

    # ---- Step 3: LLM relevance judgments ----
    print(f"Loading LLM judgments from {args.llm_generated_output} ...")
    llm_data = load_llm_relevance(args.llm_generated_output)
    print(f"Loaded judgments for {len(llm_data)} (qid, docid) pairs.")

    # ---- Step 4: model selection ----
    is_gemini   = args.model_type in GEMINI_MODELS
    is_deepseek = args.model_type in DEEPSEEK_MODELS

    # === GPT-OSS CHANGE: route GPT-OSS/Mistral/Qwen to local vLLM ===
    is_vllm     = args.model_type in VLLM_MODELS
    is_hf       = not is_gemini and not is_deepseek and not is_vllm

    if is_deepseek and not os.getenv("DEEPSEEK_API_KEY"):
        raise SystemExit("DEEPSEEK_API_KEY env var is not set.")

    if is_vllm:
        # === CHANGE 6: resolve vLLM model + tokenizer from config ===
        model_cfg       = VLLM_MODEL_CONFIGS[args.model_type]
        vllm_model_name = args.vllm_model or model_cfg["vllm_model"]
        vllm_tokenizer  = load_vllm_tokenizer(model_cfg["tokenizer"])
        model, tokenizer = None, None
        vllm_endpoint = args.vllm_base_url.rstrip("/") + "/generative_scoring"
        yes_ids, no_ids, token_details = get_yes_no_token_ids(vllm_tokenizer)
        print(f"Using vLLM generative scoring: {vllm_endpoint}")
        print(f"Model: {vllm_model_name}")
        print(f"Tokenizer: {model_cfg['tokenizer']}")
        print(f"Context length: {model_cfg['context_length']}")
        print(f"Reasoning effort: {model_cfg.get('reasoning_effort')}")
        print(f"Yes token IDs: {sorted(yes_ids)}")
        print(f"No token IDs:  {sorted(no_ids)}")
        print("Yes/No tokenizer variants:")
        for label in ("yes", "no"):
            for item in token_details[label]:
                print(f"  {label}: {item['text']!r} -> ids={item['ids']} tokens={item['tokens']}")
        # === END CHANGE 6 ===
    elif is_hf:
        model, tokenizer = load_model(args.model_type)
        vllm_model_name, vllm_tokenizer = None, None
    else:
        model, tokenizer = None, None
        vllm_model_name, vllm_tokenizer = None, None

    # ---- Step 5: output files ----
    output_dir = os.path.dirname(args.output_path) or "."
    os.makedirs(output_dir, exist_ok=True)

    prompt_var   = "variation1"
    stem         = f"judge_{args.dataset}_{prompt_var}_{args.model_type}"

    if is_gemini:
        out_filename  = os.path.join(output_dir, f"gemini_batch_{stem}.jsonl")
        meta_filename = os.path.join(output_dir, f"judge_meta_{stem}.jsonl")
        out           = open(out_filename,  "a", encoding="utf-8")
        meta_out      = open(meta_filename, "a", encoding="utf-8")
    else:
        out_filename  = os.path.join(output_dir, f"judge_logits_{stem}.jsonl")
        meta_filename = None
        out           = open(out_filename, "a", encoding="utf-8")
        meta_out      = None

    processed  = set()
    chunks_map = read_query_to_reldoc_chunks_map(args.qrel_path)

    n_rows      = 0
    n_requests  = 0

    # === CHANGE 7: async branch for vLLM (START) ===
    if is_vllm:
        # ---- Collect all (qid, docid) pairs upfront ----
        print("Collecting (qid, docid) pairs for async vLLM processing ...")
        pairs = []
        skipped_missing = 0
        for qid in qid_docid_reldocs_map:
            query_desc = qid_query_desc_map[qid]
            query_narr = qid_query_narrative_map[qid]
            for docid in qid_docid_reldocs_map[qid]:
                document_path = os.path.join(args.doc_path, docid + ".txt")
                try:
                    with open(document_path, "r", encoding="utf-8") as f:
                        doc = f.read()
                except FileNotFoundError:
                    print(f"Error: document not found: {document_path}")
                    skipped_missing += 1
                    continue
                except Exception as e:
                    print(f"Error reading {document_path}: {e}")
                    skipped_missing += 1
                    continue

                gold_spans_raw = chunks_map[qid][docid]
                gold_spans     = get_snapped_merged_spans(doc, gold_spans_raw)
                llm_entry      = llm_data.get((qid, docid))

                pairs.append(
                    (qid, docid, doc, gold_spans, llm_entry,
                     query_desc, query_narr)
                )

        print(f"Collected {len(pairs)} pairs "
              f"(skipped {skipped_missing} missing docs).")

        if not pairs:
            out.close()
            print("Nothing to do.")
            return

        counter = asyncio.run(
            _run_vllm_pipeline_async(
                pairs=pairs,
                vllm_base_url=args.vllm_base_url,
                vllm_model_name=vllm_model_name,
                vllm_tokenizer=vllm_tokenizer,
                model_cfg=model_cfg,
                out_file=out,
                concurrency=args.concurrency,
                prompt_var=prompt_var,
            )
        )

        out.close()
        if meta_out is not None:
            meta_out.close()

        print()
        print("=" * 80)
        print(f"Wrote {counter['done']} result rows to {out_filename}")
        print(f"Failed: {counter['failed']}")
        print("=" * 80)
        return
    # === CHANGE 7: async branch for vLLM (END) ===

    # ------------------------------------------------------------
    #  Synchronous path for HF / DeepSeek / Gemini
    # ------------------------------------------------------------
    for qid in qid_docid_reldocs_map:
        print(f"Starting QID: {qid}")
        query       = qid_query_desc_map[qid]
        q_narrative = qid_query_narrative_map[qid]

        for docid in qid_docid_reldocs_map[qid]:
            if (qid, docid) in processed:
                continue

            document_path = os.path.join(args.doc_path, docid + ".txt")
            try:
                with open(document_path, "r", encoding="utf-8") as f:
                    doc = f.read()
            except FileNotFoundError:
                print(f"Error: document not found: {document_path}")
                continue
            except Exception as e:
                print(f"Error reading {document_path}: {e}")
                continue

            print(f"{qid}\t{docid}", file=sys.stderr)

            query_desc = query
            query_narr = q_narrative

            gold_spans_raw = chunks_map[qid][docid]
            gold_spans     = get_snapped_merged_spans(doc, gold_spans_raw)

            rel_chunk_len  = sum(e - s for s, e in gold_spans) if gold_spans else 0
            doclen         = len(doc)
            rel_chunk_prop = rel_chunk_len / doclen if doclen else 0.0

            llm_entry     = llm_data.get((qid, docid))
            llm_rel_texts = llm_entry["relevant_texts"] if llm_entry else []
            llm_non_rel_texts = llm_entry["non_relevant_texts"] if llm_entry else []
            if not llm_entry:
                print(f"  [warn] no LLM judgment for ({qid}, {docid}); "
                      f"irrel_by_llm will equal base.")

            experiments = [
                "base",
                "rel",
                "irrel_by_llm",
                "nonrel",
            ]

            document_fn = {
                "base":                 lambda d, s: d,
                "rel":                  lambda d, s: extract_gold_answer(d, s),
                "irrel_by_llm": lambda d, s: " ".join(llm_non_rel_texts),
                "nonrel":               lambda d, s: remove_gold_answer(d, s),
            }

            results = {
                "qid": qid,
                "docid": docid,
                "rel_chunk_len":  rel_chunk_len,
                "doclen":         doclen,
                "rel_chunk_prop": rel_chunk_prop,
                "n_llm_relevant": len(llm_rel_texts),
            }

            # ---------------- Gemini ----------------
            if is_gemini:
                meta_row = dict(results)
                meta_row["llm_relevant_texts"] = llm_rel_texts

                for ex in experiments:
                    document_text   = document_fn[ex](doc, gold_spans)
                    document_text_s = " ".join(document_text.strip().split())

                    prompt = eval(f"build_judge_prompt_{prompt_var}")(
                        query_title="",
                        query_desc=query_desc,
                        query_narr=query_narr,
                        document=document_text_s,
                    )

                    request_id = f"{qid}__{docid}__{ex}"
                    out.write(json.dumps(
                        build_gemini_batch_request(request_id, prompt),
                        ensure_ascii=False,
                    ) + "\n")
                    n_requests += 1

                    meta_row[f"final_doclen_{ex}"] = len(document_text_s)

                out.flush()
                meta_out.write(json.dumps(meta_row, ensure_ascii=False) + "\n")
                meta_out.flush()
                n_rows += 1
                processed.add((qid, docid))
                continue

            # ---------------- DeepSeek / HF ----------------
            for ex in experiments:
                document_text   = document_fn[ex](doc, gold_spans)
                document_text_s = " ".join(document_text.strip().split())

                prompt = eval(f"build_judge_prompt_{prompt_var}")(
                    query_title="",
                    query_desc=query_desc,
                    query_narr=query_narr,
                    document=document_text_s,
                )

                # === CHANGE 8: token-length check for the sync path (START) ===
                if tokenizer is not None:
                    token_count = len(
                        tokenizer.encode(prompt, add_special_tokens=True)
                    )
                    if (token_count + MAX_NEW_TOKENS + CHAT_TEMPLATE_BUFFER
                            > MAX_CONTEXT):
                        print(f"  [skip] prompt too long for "
                              f"{qid}/{docid}/{ex}: "
                              f"{token_count} tokens")
                        continue
                # === CHANGE 8: token-length check for the sync path (END) ===

                # -------- DeepSeek --------
                if is_deepseek:
                    try:
                        raw_resp = call_deepseek(prompt, args.model_type)
                    except Exception as e:
                        print(f"  [error] DeepSeek call failed for "
                              f"{qid}/{docid}/{ex}: {e}")
                        raw_resp = None

                    answer = parse_yes_no(raw_resp)
                    results[f"answer_{ex}"]       = answer
                    results[f"final_doclen_{ex}"] = len(document_text_s)
                    results[f"binary_entropy_{ex}"] = (
                        0.0 if answer in ("yes", "no") else None
                    )

                # -------- HF --------
                else:
                    logits_yes, logits_no, max_token = get_yes_no_logits(
                        model, tokenizer, prompt
                    )

                    if not logits_yes or not logits_no:
                        print(f"  [warn] empty Yes/No logit list for "
                              f"{qid}/{docid}/{ex} — skipping stats")
                        stats = {
                            "p_yes": None, "p_no": None,
                            "yes_entropy": None, "no_entropy": None,
                            "binary_entropy": None, "log_odds_yes": None,
                        }
                    else:
                        stats = yes_no_probs_and_entropy(logits_yes, logits_no)

                    results[f"logits_yes_{ex}"]     = [float(v) for v in logits_yes]
                    results[f"logits_no_{ex}"]      = [float(v) for v in logits_no]
                    results[f"p_yes_{ex}"]          = stats["p_yes"]
                    results[f"p_no_{ex}"]           = stats["p_no"]
                    results[f"yes_entropy_{ex}"]    = stats["yes_entropy"]
                    results[f"no_entropy_{ex}"]     = stats["no_entropy"]
                    results[f"binary_entropy_{ex}"] = stats["binary_entropy"]
                    results[f"log_odds_yes_{ex}"]   = stats["log_odds_yes"]
                    results[f"final_doclen_{ex}"]   = len(document_text_s)
                    results[f"max_token_{ex}"]      = max_token

                    torch.cuda.empty_cache()
                    gc.collect()

            # ---- mean_yes for DeepSeek ----
            if is_deepseek:
                answers = [results.get(f"answer_{ex}") for ex in KEY_EXPERIMENTS]
                valid   = [a for a in answers if a in ("yes", "no")]
                results["mean_yes"] = (
                    sum(1 for a in valid if a == "yes") / len(valid)
                    if valid else None
                )

            out.write(json.dumps(results) + "\n")
            out.flush()
            n_rows += 1
            processed.add((qid, docid))

    out.close()
    if meta_out is not None:
        meta_out.close()

    print()
    print("=" * 80)
    if is_gemini:
        print(f"Wrote {n_requests} Gemini batch requests to {out_filename}")
        print(f"Wrote {n_rows} meta rows to {meta_filename}")
    else:
        print(f"Wrote {n_rows} result rows to {out_filename}")
    print("=" * 80)


if __name__ == "__main__":
    main()