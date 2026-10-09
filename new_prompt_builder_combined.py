import argparse
import asyncio
import json
import os
import xml.etree.ElementTree as ET
from utils import process_queries, split_document, process_qrels
import nltk
from nltk.tokenize import sent_tokenize
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)
import torch
import random
import numpy as np
from dotenv import load_dotenv
load_dotenv()

# >>> CHANGED: async OpenAI client for DeepSeek
from openai import AsyncOpenAI

seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


# >>> CHANGED: model registries
GEMINI_MODELS   = ["gemini-3.1-flash-lite"]
DEEPSEEK_MODELS = ["deepseek-flash", "deepseek-v4-flash", "deepseek-chat", "deepseek-reasoner"]  # add whatever variants you want
HF_MODELS       = ["llama-8b", "qwen-7b", "llama-70b", "qwen-72b"]

def load_model(model_type):
    if model_type == "llama-8b":
        model_name = "meta-llama/Llama-3.1-8B-Instruct"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.bfloat16, device_map="auto",
        )
    elif model_type == "qwen-7b":
        model_name = "Qwen/Qwen2.5-7B-Instruct"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.bfloat16, device_map="auto",
        )
    elif model_type == "llama-70b":
        model_name = "meta-llama/Llama-3.1-70B-Instruct"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_name, quantization_config=quantization_config, device_map="auto",
        )
    elif model_type == "qwen-72b":
        model_name = "Qwen/Qwen2.5-72B-Instruct"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_name, quantization_config=quantization_config,
            device_map="auto", token=True,
        )
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    model.eval()
    return model, tokenizer


# ------------------------------------------------------------
# Prompt
# ------------------------------------------------------------

INSTRUCTION = """Task: You are given a user's query and a document. Analyze the given query and the given document, and for each sentence of the document, determine whether the sentence addresses the information need expressed in the query.

Instructions:

Read and understand the information need underlying the user's query.
Read the document keeping the user's query in mind.
Each document is given as a list of its constituent sentences. The sentences occur in the list in the same order in which they occur in the original document. Consider each sentence of the document along with its surrounding context, and determine whether it addresses the user's information need. Accordingly, output YES (1) or NO (0).

Output a JSON array with one object per sentence, in the same order as the input, each with: - "id : the sentence number (integer, matching the input numbering) - "label": 1 if the sentence addresses the query's information need, 0 if it does not Output ONLY the JSON array. No explanation, no markdown code fences, no extra text.
Do not generate any extra id.


Input format:
<query>: {q_desc}
<detailed query>: {q_narr}
<sentences>: {doc}
output:
"""


def format_sentences(sentences):
    return "\n".join(
        f"{sentence['id']:03d}: {sentence['text']}"
        for sentence in sentences
    )


def build_prompt(q_desc, q_narr, sentences):
    formatted_doc = format_sentences(sentences)
    prompt = INSTRUCTION.format(q_desc=q_desc, q_narr=q_narr, doc=formatted_doc)
    return prompt.strip()


def generate_output(model, tokenizer, prompt):
    messages = [{"role": "user", "content": prompt}]
    formatted_prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
    )
    inputs = tokenizer(formatted_prompt, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=8192,
            do_sample=False,
            temperature=None,
            top_p=None,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated_tokens = outputs[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()


# ------------------------------------------------------------
# >>> CHANGED: DeepSeek async helpers
# ------------------------------------------------------------

DEEPSEEK_SYSTEM_PROMPT = (
    "You are an expert at determining sentence-level relevance of documents "
    "to information needs. Follow the instructions in the user prompt exactly."
)


async def call_deepseek_async(client, prompt, model_type, semaphore, max_retries=3):
    """One async DeepSeek call with retry + concurrency control."""
    async with semaphore:
        for attempt in range(max_retries):
            try:
                response = await client.chat.completions.create(
                    model=model_type,
                    messages=[
                        {"role": "system", "content": DEEPSEEK_SYSTEM_PROMPT},
                        {"role": "user",   "content": prompt},
                    ],
                    extra_body = {"thinking": {"type": "disabled"}},
                    stream=False,
                    max_tokens=8192,
                    temperature=0.0,
                    top_p=1,
                )
                return response.choices[0].message.content
            except Exception as e:
                if attempt == max_retries - 1:
                    print(f"[DeepSeek] FAILED after {max_retries} tries: {e}")
                    return None
                wait = 0.5 * (2 ** attempt) + random.random() * 0.2
                print(f"[DeepSeek] retry {attempt + 1} in {wait:.2f}s: {e}")
                await asyncio.sleep(wait)


async def run_deepseek_pipeline(pending, args, output_file, concurrency=16):
    """Fire all DeepSeek requests concurrently, stream results to file."""
    client = AsyncOpenAI(
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        base_url="https://api.deepseek.com",
    )
    semaphore = asyncio.Semaphore(concurrency)

    async def worker(req):
        out = await call_deepseek_async(
            client, req["prompt"], args.model_type, semaphore
        )
        result = {
            "qid": req["qid"],
            "q_desc": req["q_desc"],
            "q_narrative": req["q_narrative"],
            "docid": req["docid"],
            "doc": req["doc"],
            "sentences": req["sentences"],
            "prompt_type": args.prompt_type,
            "model_type": args.model_type,
            "prompt": req["prompt"],
            "generated_output": out,
        }
        # Write as soon as each task finishes so a crash doesn't lose progress
        output_file.write(json.dumps(result, ensure_ascii=False) + "\n")
        output_file.flush()
        print(f"[DeepSeek] done qid={req['qid']} docid={req['docid']}")

    await asyncio.gather(*(worker(r) for r in pending))


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset",       type=str, required=True)
    parser.add_argument("--output_path",   type=str, required=True)
    parser.add_argument("--query_path",    type=str, required=True)
    parser.add_argument("--qrel_path",     type=str, required=True)
    parser.add_argument("--doc_path",      type=str, required=True)
    parser.add_argument("--prompt_type",   type=str, required=True)
    parser.add_argument("--model_type",    type=str, required=True)
    parser.add_argument("--closed_weight", action="store_true")
    # >>> CHANGED: concurrency knob for DeepSeek
    parser.add_argument("--concurrency",   type=int, default=16,
                        help="Max concurrent DeepSeek requests")
    args = parser.parse_args()

    # ---- Step 1: queries ----
    (qid_query_map,
     qid_query_desc_map,
     qid_query_narrative_map) = process_queries(args.query_path)

    # ---- Step 2: qrels ----
    qid_docid_reldocs_map = process_qrels(args.qrel_path)

    # ---- Load model only for HF models ----
    is_gemini   = args.model_type in GEMINI_MODELS
    is_deepseek = args.model_type in DEEPSEEK_MODELS

    if is_deepseek and not os.getenv("DEEPSEEK_API_KEY"):
        raise SystemExit("DEEPSEEK_API_KEY env var is not set.")

    if not is_gemini and not is_deepseek:
        model, tokenizer = load_model(args.model_type)
    else:
        model, tokenizer = None, None

    # ---- Step 3: build prompts / dispatch ----
    output_dir = os.path.dirname(args.output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    output_file = open(args.output_path, "a", encoding="utf-8")

    batch_requests   = []   # for Gemini
    deepseek_pending = []   # >>> CHANGED: for DeepSeek
    n_hf_written     = 0

    print(f"Size of relevant document map: {len(qid_docid_reldocs_map)}")

    for qid in qid_docid_reldocs_map:
        print(f"Starting QID: {qid}")
        query      = qid_query_desc_map[qid]
        q_narrative = qid_query_narrative_map[qid]

        for docid in qid_docid_reldocs_map[qid]:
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

            print(f"docid: {docid}")
            sentences = split_document(doc)
            print(f"  number of sentences/chunks: {len(sentences)}")

            prompt = build_prompt(
                q_desc=query, q_narr=q_narrative, sentences=sentences,
            )

            # ----- HF: run synchronously -----
            if not is_gemini and not is_deepseek:
                output_text = generate_output(model, tokenizer, prompt)
                result = {
                    "qid": qid, "q_desc": query, "q_narrative": q_narrative,
                    "docid": docid, "doc": doc, "sentences": sentences,
                    "prompt_type": args.prompt_type,
                    "model_type": args.model_type,
                    "prompt": prompt, "generated_output": output_text,
                }
                output_file.write(json.dumps(result, ensure_ascii=False) + "\n")
                output_file.flush()
                n_hf_written += 1
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            # ----- Gemini: queue batch request -----
            elif is_gemini:
                batch_requests.append({
                    "id": f"{qid}_{docid}",
                    "request": {
                        "system_instruction": {"parts": [{"text": (
                            "You are an expert at determining "
                            "sentence-level relevance of documents "
                            "to information needs. Follow the "
                            "instructions in the user prompt exactly."
                        )}]},
                        "contents": [{"role": "user",
                                      "parts": [{"text": prompt}]}],
                        "generationConfig": {
                            "temperature": 0.0, "topP": 1.0,
                            "maxOutputTokens": 8192,
                        },
                    },
                })

            # ----- DeepSeek: queue async job -----
            else:
                deepseek_pending.append({
                    "qid": qid, "q_desc": query, "q_narrative": q_narrative,
                    "docid": docid, "doc": doc, "sentences": sentences,
                    "prompt": prompt,
                })

        print(f"Completed QID: {qid}")

    # ---- Step 4: flush queues ----
    if is_gemini:
        for req in batch_requests:
            output_file.write(json.dumps(req, ensure_ascii=False) + "\n")
        output_file.flush()

    if is_deepseek:
        print(f"\n>>> Running {len(deepseek_pending)} DeepSeek requests "
              f"with concurrency={args.concurrency}")
        asyncio.run(run_deepseek_pipeline(
            deepseek_pending, args, output_file,
            concurrency=args.concurrency,
        ))

    output_file.close()

    print()
    print("=" * 80)
    print(f"Generated prompts: {n_hf_written + len(batch_requests) + len(deepseek_pending)}")
    print(f"Saved to: {args.output_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
