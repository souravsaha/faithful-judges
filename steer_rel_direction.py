"""
steer_rel_direction.py

Steers the judge model's hidden activations toward "this document is
relevant" (rel) and away from "this document is not relevant" (nonrel),
using the same activation-steering recipe as
abrvkh/explainability_toolkit's phi3_steering_vectors.ipynb
(act/steering_vectors.py: find_steering_vecs + do_steering), but built
from YOUR rel/nonrel document variants (extract_gold_answer /
remove_gold_answer) instead of the notebook's love/hate toy example.

--------------------------------------------------------------------
How the direction is defined
--------------------------------------------------------------------
In the notebook:
    sv = find_steering_vecs(base_toks=hate_toks, target_toks=love_toks)
       = mean(love_activations - hate_activations)   # target - base
    do_steering(..., scale=-27)   # hook does: act = act - scale*sv
                                   #          = act + 27*sv
                                   # -> pushes toward love, away from hate

Here we define:
    sv = mean(rel_activations - nonrel_activations)   # target=rel, base=nonrel

and our hook does act = act + scale*sv directly (no sign flip needed --
see `steer_hook` below), so:
    scale > 0  -> steer TOWARD "rel"   (contains the gold answer span)
                  and AWAY FROM "nonrel" (gold answer span removed)
    scale < 0  -> the opposite (sanity-check / ablation direction)

--------------------------------------------------------------------
What gets evaluated at test time
--------------------------------------------------------------------
For every held-out (qid, docid) pair, we build FIVE document variants
(same as run_contrafactual_remaining.py's experiment loop):
    "base"                 -> the document, unmodified
    "rel"                  -> only the gold answer span(s)
    "nonrel"                -> the document with the gold answer span(s) removed
    "remove_random_nonrel" -> a random non-gold span removed (control for "nonrel")
    "remove_random"        -> a random span removed regardless of gold/non-gold (control for "rel")

...and for each variant we record BOTH the baseline (unsteered) yes/no
logits and the steered yes/no logits, at every layer being swept. This
lets you check whether steering toward "rel" recovers relevance
judgments that were lost by span removal, and whether it doesn't
spuriously flip judgments on documents where nothing relevant was
touched.

--------------------------------------------------------------------
Usage
--------------------------------------------------------------------
    python3 steer_rel_direction.py inex-09 llama-8b \
        --layer 12 --scale 8 --n_train_pairs 40 --n_test_pairs 20

    # sweep layers instead of fixing one:
    python3 steer_rel_direction.py inex-10 qwen-7b --scale 8
"""
import sys
import argparse
import gc
import json

import torch
from einops import einsum
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

from utils import get_yes_no_logits
from prompt_build import build_judge_prompt_variation1
from span_utils import (
    get_snapped_merged_spans,
    extract_gold_answer,
    remove_gold_answer,
    remove_random_nonrel,
    remove_random,
)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--inex_year_train", choices=["inex-09", "inex-10"])
parser.add_argument("--inex_year_test", choices=["inex-09", "inex-10"])

parser.add_argument("--model_type",
                     choices=["llama-8b", "llama-70b", "qwen-72b", "qwen-7b", "mistral-7b"])
parser.add_argument("--layer", type=int, default=None,
                     help="Single decoder layer index to steer at. "
                          "If omitted, sweeps every layer and reports each.")
parser.add_argument("--scale", type=float, default=8.0,
                     help="Steering strength. Positive = toward 'rel', away from 'nonrel'.")
parser.add_argument("--proj", action="store_true",
                     help="Project the steering vector onto the activation before adding it "
                          "(directional-ablation style) instead of a plain additive nudge.")
parser.add_argument("--n_train_pairs", type=int, default=40,
                     help="Number of qid/docid pairs used to BUILD the steering vector.")
parser.add_argument("--n_test_pairs", type=int, default=20,
                     help="Number of held-out qid/docid pairs used to EVALUATE steering.")
parser.add_argument("--batch_size", type=int, default=4,
                     help="Batch size when building the steering vector.")
args = parser.parse_args()

inex_year_train = args.inex_year_train
inex_year_test = args.inex_year_test

model_type = args.model_type
prompt_var = "variation1"

if inex_year_train == "inex-09":
    from data_getter.y2009 import (
        q_d_pairs_2009 as q_d_pairs_train,
        chunks_map_2009 as chunks_map_train,
        topics_2009 as topics_train,
    )
    year_train = "2009"
else:
    # TODO
    print("Not supported")
if inex_year_test == "inex-10":
    from data_getter.y2010 import (
        q_d_pairs_2010 as q_d_pairs_test,
        chunks_map_2010 as chunks_map_test,
        topics_2010 as topics_test,
    )
    year_test = "2010"

else:
    # TODO
    print("not supported")


# ---------------------------------------------------------------------------
# Model loading (mirrors run_contrafactual_remaining.py)
# ---------------------------------------------------------------------------
def load_model(model_type):
    if model_type == "llama-8b":
        model_name = "meta-llama/Llama-3.1-8B-Instruct"
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_auth_token=True)
        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.bfloat16, device_map="auto",
        )
    elif model_type == "llama-70b":
        model_name = "meta-llama/Llama-3.1-70B-Instruct"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        qconf = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
        model = AutoModelForCausalLM.from_pretrained(
            model_name, quantization_config=qconf, device_map="auto", token=True,
        )
    elif model_type == "qwen-72b":
        model_name = "Qwen/Qwen2.5-72B-Instruct"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        qconf = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
        model = AutoModelForCausalLM.from_pretrained(
            model_name, quantization_config=qconf, device_map="auto", token=True,
        )
    elif model_type == "qwen-7b":
        model_name = "Qwen/Qwen2.5-7B-Instruct"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        qconf = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
        model = AutoModelForCausalLM.from_pretrained(
            model_name, quantization_config=qconf, device_map="auto", token=True,
        )
    elif model_type == "mistral-7b":
        model_name = "mistralai/Mistral-7B-Instruct-v0.3"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        qconf = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
        model = AutoModelForCausalLM.from_pretrained(
            model_name, quantization_config=qconf, device_map="auto", token=True,
        )
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")
    model.eval()
    return model, tokenizer


model, tokenizer = load_model(model_type)
device = model.device

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
# left-padding keeps the LAST real token at index -1 regardless of doc length,
# which is what we need when we take the last-token hidden state as the
# per-example representation.
tokenizer.padding_side = "left"


# ---------------------------------------------------------------------------
# Document variants used at TEST time (mirrors run_contrafactual_remaining.py)
# ---------------------------------------------------------------------------
experiments = [
    "base",
    "rel",
    "nonrel",
    "remove_random_nonrel",
    # "remove_random",
]

document_fn = {
    "base": lambda doc, spans: doc,
    "rel": extract_gold_answer,
    "nonrel": remove_gold_answer,
    "remove_random_nonrel": remove_random_nonrel,
    # "remove_random": remove_random,
}


# ---------------------------------------------------------------------------
# Build rel / nonrel document texts for a set of qid/docid pairs
# (used ONLY to build the steering vector, from the TRAIN split)
# ---------------------------------------------------------------------------
def load_pairs(rows):
    """
    For each (qid, docid) row, build the 'rel' prompt (gold answer span only)
    and the 'nonrel' prompt (gold answer span removed), using the SAME
    machinery as run_contrafactual_remaining.py.
    Returns two lists of chat-formatted messages: rel_msgs, nonrel_msgs
    """
    rel_msgs, nonrel_msgs = [], []
    for row in rows:
        qid = str(row.qid)
        docid = str(row.docid)
        try:
            query_title = topics_train[qid]["title"]
            query_desc = topics_train[qid]["desc"]
            query_narr = topics_train[qid]["narr"]

            doc_path = f"./data/reldocs/{year_train}/{docid}.txt"
            with open(doc_path, "r") as f:
                orig_document_text = f.read()

            gold_spans_raw = chunks_map_train[qid][docid]
            gold_spans = get_snapped_merged_spans(orig_document_text, gold_spans_raw)

            rel_text = extract_gold_answer(orig_document_text, gold_spans)
            nonrel_text = remove_gold_answer(orig_document_text, gold_spans)

            rel_text_s = " ".join(rel_text.strip().split())
            nonrel_text_s = " ".join(nonrel_text.strip().split())

            rel_prompt = build_judge_prompt_variation1(
                query_title=query_title, query_desc=query_desc,
                query_narr=query_narr, document=rel_text_s,
            )
            nonrel_prompt = build_judge_prompt_variation1(
                query_title=query_title, query_desc=query_desc,
                query_narr=query_narr, document=nonrel_text_s,
            )
            rel_msgs.append([{"role": "user", "content": rel_prompt}])
            nonrel_msgs.append([{"role": "user", "content": nonrel_prompt}])
        except Exception as e:
            print(f"Skipping {qid}/{docid} while building steering data: {e}", file=sys.stderr)
            continue
    return rel_msgs, nonrel_msgs

# TODO: max_length is difficult for us
def tokenize_pair(tokenizer, rel_msgs, nonrel_msgs):
    """
    Tokenize rel and nonrel messages TOGETHER so left-padding produces
    matching, comparable [len, seq_len] tensors (required by
    find_steering_vecs, which asserts base_toks.shape == target_toks.shape).
    """
    combined = rel_msgs + nonrel_msgs
    toks = tokenizer.apply_chat_template(
        combined,
        padding=True,
        truncation=True,
        max_length=4096,
        return_tensors="pt",
        return_dict=True,
        add_generation_prompt=True,
    ).input_ids
    n = len(rel_msgs)
    return toks[:n], toks[n:]


# ---------------------------------------------------------------------------
# Steering vector: direction = rel - nonrel   (target=rel, base=nonrel)
# ---------------------------------------------------------------------------
def find_steering_vec(model, base_toks, target_toks, layer, batch_size=4, pos=-1):
    """
    Adapted from abrvkh/explainability_toolkit act/steering_vectors.py.
    Returns mean(target_activations - base_activations) at `layer`, at
    token position `pos` (default: last token).
    """
    assert base_toks.shape == target_toks.shape
    num_its = len(range(0, base_toks.shape[0], batch_size))
    steering_vec = None

    activations = {}

    def get_activation(name):
        def hook(module, input):
            activations[name] = input[0]
        return hook

    for i in tqdm(range(0, base_toks.shape[0], batch_size), desc=f"layer {layer}"):
        h = model.model.layers[layer].register_forward_pre_hook(get_activation(layer))
        with torch.no_grad():
            model(base_toks[i:i + batch_size].to(device))
            base_out = activations[layer]
            model(target_toks[i:i + batch_size].to(device))
            target_out = activations[layer]
        h.remove()

        diff = torch.mean(
            target_out[:, pos, :].detach().cpu().float()
            - base_out[:, pos, :].detach().cpu().float(),
            dim=0,
        ) / num_its
        steering_vec = diff if steering_vec is None else steering_vec + diff

        del base_out, target_out
        torch.cuda.empty_cache()
        gc.collect()

    return steering_vec  # [hidden_size], direction: rel - nonrel


# ---------------------------------------------------------------------------
# Apply steering during a forward pass (hook adds scale * sv directly)
# ---------------------------------------------------------------------------
def register_steering_hook(model, steering_vec, layer, scale=8.0, proj=False):
    """
    Registers a forward-pre-hook on `layer` (int or list[int]) that does:
        activation = activation + scale * steering_vec
    (no sign flip needed here, unlike the notebook's `- scale*sv` convention)

    scale > 0  -> steer TOWARD rel, AWAY FROM nonrel
    scale < 0  -> steer the opposite way
    """
    sv = steering_vec.to(device)

    def make_hook():
        def hook(module, input):
            act = input[0]
            sv_ = sv.to(act.dtype)
            if proj:
                # directional-ablation style: push along the unit direction
                # scaled by how much of it is already present, rather than a
                # flat additive nudge
                sv_unit = sv_ / sv_.norm()
                comp = einsum(act, sv_unit.view(-1, 1), "b l h, h s -> b l s") * sv_unit
                act = act + scale * comp
            else:
                act = act + scale * sv_
            return (act,) + tuple(input[1:])
        return hook

    if isinstance(layer, int):
        layers = [layer]
    else:
        layers = layer

    handles = []
    for lyr_idx in layers:
        handles.append(model.model.layers[lyr_idx].register_forward_pre_hook(make_hook()))
    return handles


def remove_hooks(handles):
    for h in handles:
        h.remove()


# TODO : learn on inex-09 and run it on inex-10
# TODO : learn on llama-boromodel-inex-09 and run it on llama8-inex-09

# TODO : learn on inex-10 and run it on inex-09
# TODO : learn on llama-boromodel-inex-10 and run it on llama8-inex-10

# ---------------------------------------------------------------------------
# Main: build steering vector, then evaluate baseline vs. steered judging
# across all document variants (base/rel/nonrel/remove_random_nonrel/remove_random)
# ---------------------------------------------------------------------------
# q_d_pairs_f = q_d_pairs[q_d_pairs.rel_chunk_prop > 0.5]
q_d_pairs_f = q_d_pairs_train

q_d_pairs_f = q_d_pairs_f.sort_values(
    ["max_precision", "qid", "docid"], kind="mergesort"
).reset_index(drop=True)

q_d_pairs_test = q_d_pairs_test.sort_values(
    ["max_precision", "qid", "docid"], kind="mergesort"
).reset_index(drop=True)

all_rows = list(q_d_pairs_f.itertuples(index=False))
train_rows = all_rows
test_rows = list(q_d_pairs_test.itertuples(index=False))
# test_rows = all_rows[args.n_train_pairs: args.n_train_pairs + args.n_test_pairs]

print(f"Building steering vector from {len(train_rows)} pairs, "
      f"evaluating on {len(test_rows)} held-out pairs.", file=sys.stderr)

rel_msgs, nonrel_msgs = load_pairs(train_rows)
rel_toks, nonrel_toks = tokenize_pair(tokenizer, rel_msgs, nonrel_msgs)

num_layers = len(model.model.layers)
layers_to_try = [args.layer] if args.layer is not None else list(range(1, num_layers))

out_filename = f"steering_rel_nonrel_{year_test}_{model_type}.jsonl"
out = open(out_filename, "a")

for layer in layers_to_try:
    steering_vec = find_steering_vec(
        model, nonrel_toks, rel_toks, layer, batch_size=args.batch_size
    )  # direction: rel - nonrel

    for row in test_rows:
        qid = str(row.qid)
        docid = str(row.docid)
        try:
            query_title = topics_test[qid]["title"]
            query_desc = topics_test[qid]["desc"]
            query_narr = topics_test[qid]["narr"]

            doc_path = f"./data/reldocs/{year_test}/{docid}.txt"
            with open(doc_path, "r") as f:
                orig_document_text = f.read()

            gold_spans_raw = chunks_map_test[qid][docid]
            gold_spans = get_snapped_merged_spans(orig_document_text, gold_spans_raw)

            rel_text_for_stats = extract_gold_answer(orig_document_text, gold_spans)
            rel_chunk_len = len(" ".join(rel_text_for_stats.strip().split()))
            doclen = len(" ".join(orig_document_text.strip().split()))
            rel_chunk_prop = rel_chunk_len / doclen if doclen > 0 else 0.0

            results = {
                "qid": qid,
                "docid": docid,
                "layer": layer,
                "scale": args.scale,
                "proj": args.proj,
                "rel_chunk_len": rel_chunk_len,
                "doclen": doclen,
                "rel_chunk_prop": rel_chunk_prop,
            }

            for ex in experiments:
                document_text = document_fn[ex](orig_document_text, gold_spans)
                document_text_s = " ".join(document_text.strip().split())
                prompt = build_judge_prompt_variation1(
                    query_title=query_title, query_desc=query_desc,
                    query_narr=query_narr, document=document_text_s,
                )

                # --- baseline (no steering) ---
                logits_yes_base, logits_no_base, max_token_base = get_yes_no_logits(
                    model, tokenizer, prompt
                )
                torch.cuda.empty_cache()
                gc.collect()

                # --- steered: push toward 'rel', away from 'nonrel' ---
                handles = register_steering_hook(
                    model, steering_vec, layer, scale=args.scale, proj=args.proj
                )
                logits_yes_steer, logits_no_steer, max_token_steer = get_yes_no_logits(
                    model, tokenizer, prompt
                )
                remove_hooks(handles)
                torch.cuda.empty_cache()
                gc.collect()

                results.update({
                    f"logits_yes_{ex}_baseline": logits_yes_base,
                    f"logits_no_{ex}_baseline": logits_no_base,
                    f"max_token_{ex}_baseline": max_token_base,
                    f"logits_yes_{ex}_steered": logits_yes_steer,
                    f"logits_no_{ex}_steered": logits_no_steer,
                    f"max_token_{ex}_steered": max_token_steer,
                    f"final_doclen_{ex}": len(document_text_s),
                })

                print(
                    f"layer={layer} {qid}\t{docid}\t{ex}\t"
                    f"baseline={max_token_base}\tsteered={max_token_steer}",
                    file=sys.stderr,
                )

            out.write(json.dumps(results) + "\n")
            out.flush()
        except Exception as e:
            print(f"Skipping {qid}/{docid} at layer {layer}: {e}", file=sys.stderr)
            continue

out.close()
