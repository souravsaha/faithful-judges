""" Run as python3 run_steering.py inex-09/inex-10 model-type """
import sys
import gc
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import json
from transformers import BitsAndBytesConfig
from utils import get_yes_no_logits
from prompt_build import build_judge_prompt_variation1, build_judge_prompt_variation2

from span_utils import (
    get_snapped_merged_spans,
    extract_gold_answer,
    remove_gold_answer,
    remove_random,
    remove_random_nonrel,
)

if len(sys.argv) !=3 :
    print("Usage: python3 run_contrafactual.py <inex-year> <model>")
    sys.exit(1)

inex_year = sys.argv[1]
model_type = sys.argv[2]

if inex_year not in ["inex-09", "inex-10"]:
    print("Valid dataset types: inex-09, inex-10")
    sys.exit(1)

if inex_year == "inex-09":
    from data_getter.y2009 import (
        q_d_pairs_2009 as q_d_pairs,
        chunks_map_2009 as chunks_map,
        topics_2009 as topics,
    )
    year = "2009"
else: 
    from data_getter.y2010 import (
        q_d_pairs_2010 as q_d_pairs,
        chunks_map_2010 as chunks_map,
        topics_2010 as topics,
    )

    year = "2010"


def get_yes_no_logprobs_for_gpt(model, tokenizer, prompt, sampling_params):
    # Pass the prompt to vLLM. use_tqdm=False stops it from printing a progress bar per prompt
    outputs = model.generate([prompt], sampling_params, use_tqdm=False)
    
    # outputs[0].outputs[0].logprobs[0] contains a dictionary of {token_id: Logprob object} for the first generated token
    first_token_logprobs = outputs[0].outputs[0].logprobs[0]

    def word_logprobs(word):
        variants = {
            word,
            word.lower(),
            word.upper(),
            f" {word}",
            f" {word.lower()}",
            f" {word.upper()}",
        }
        token_ids = set()
        for v in variants:
            token_ids.update(tokenizer.encode(v, add_special_tokens=False))

        # Extract the logprob if the token is in the top K returned by vLLM
        # Defaulting to -inf if the token wasn't in the top predictions
        return [
            first_token_logprobs[t].logprob 
            for t in token_ids 
            if t in first_token_logprobs
        ]

    logprobs_yes = word_logprobs("Yes")
    logprobs_no = word_logprobs("No")

    # The actual string token the model chose as most likely
    max_token = outputs[0].outputs[0].text

    return logprobs_yes, logprobs_no, max_token



prompt_var = "variation1"
out_filename = f"judge_logits_{year}_{prompt_var}_{model_type}.jsonl"

print("Number of q-d pairs:", len(q_d_pairs))
# Update: changed below line
q_d_pairs = q_d_pairs[q_d_pairs.rel_chunk_prop > 0.5]

q_d_pairs = q_d_pairs.sort_values(
    ["max_precision", "qid", "docid"], kind="mergesort"
).reset_index(drop=True)
print("Number of q-d pairs after fraction removal:", len(q_d_pairs))

if model_type == "llama-8b":
    MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_auth_token=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )

elif model_type == "llama-70b":
    model_name = "meta-llama/Llama-3.1-70B-Instruct"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    quantization_config = BitsAndBytesConfig(load_in_4bit = True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=quantization_config, device_map="auto", token=True)
    # print("Not yet supported")
    # sys.exit(1)
# TODO:

elif model_type == "qwen-72b":
    model_name = "Qwen/Qwen2.5-72B-Instruct"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    quantization_config = BitsAndBytesConfig(load_in_4bit = True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=quantization_config, device_map="auto", token=True)

elif model_type == "gpt-20b":
    model_name = "openai/gpt-oss-20b"
    from vllm import LLM, SamplingParams

    model = LLM(model=model_name, tensor_parallel_size = 1, trust_remote_code=True)
    tokenizer = model.get_tokenizer()
    sampling_params = SamplingParams(max_tokens=1, logprobs=100, temperature=0.0)


    # from transformers import Mxfp4Config, AutoConfig
    # config = AutoConfig.from_pretrained(model_name)
    # config.torch_dtype = torch.bfloat16

    # quantization_config = Mxfp4Config(compute_dtype=torch.bfloat16)

    # quantization_config = BitsAndBytesConfig(
    #     load_in_4bit=True,
    #     bnb_4bit_use_double_quant=True,
    #     bnb_4bit_quant_type="nf4",
    #     bnb_4bit_compute_dtype=torch.bfloat16
    # )
    # tokenizer = AutoTokenizer.from_pretrained(model_name)
    # model = AutoModelForCausalLM.from_pretrained(
    #     model_name,
    #     quantization_config=quantization_config,
    #     device_map="auto",
    #     torch_dtype=torch.bfloat16
    # )
    # tokenizer = AutoTokenizer.from_pretrained(model_name)
    # model = AutoModelForCausalLM.from_pretrained(model_name,config=config, quantization_config=quantization_config,  device_map="auto", torch_dtype=torch.bfloat16)

elif model_type == "qwen-7b":
    model_name = "Qwen/Qwen2.5-7B-Instruct"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    quantization_config = BitsAndBytesConfig(load_in_4bit = True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=quantization_config, device_map="auto", token=True)

elif model_type == "mistral-7b":
    model_name = "mistralai/Mistral-7B-Instruct-v0.3"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    quantization_config = BitsAndBytesConfig(load_in_4bit = True, bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=quantization_config, device_map="auto", token=True)

if model_type != "gpt-20b":
    model.eval()

processed = set()
try:
    with open(out_filename) as f:
        for line in f:
            obj = json.loads(line)
            processed.add((obj["qid"], obj["docid"]))
except FileNotFoundError:
    pass

out = open(out_filename, "a")

for row in q_d_pairs.itertuples(index=False):
    qid = str(row.qid)
    docid = str(row.docid)
    # this one causing some problem in remove_random_nonrel algorithm in 2009
    if (qid, docid) == ("2009043", "788460"):
        continue
    # this one causing causing error in 2010 because of being too large
    if (qid, docid) == ("2010016", "3156692"):
        continue
    if (qid, docid) == ("2010016", "18756507"):
        continue
    if (qid, docid) == ("2010040", "18482492"): #2010016 83496
        continue
    rel_chunk_len = row.rel_chunk_len
    doclen = row.doclen
    rel_chunk_prop = row.rel_chunk_prop

    if (qid, docid) in processed:
        continue

    print(f"{qid}\t{docid}", file=sys.stderr)

    query_title = topics[qid]["title"]
    query_desc = topics[qid]["desc"]
    query_narr = topics[qid]["narr"]

    doc_path = f"./data/reldocs/{year}/{docid}.txt"
    with open(doc_path, "r") as f:
        orig_document_text = f.read()

    gold_spans_raw = chunks_map[qid][docid]
    gold_spans = get_snapped_merged_spans(orig_document_text, gold_spans_raw)

    experiments = [
        "base",
        "rel",
        "nonrel",
    #    "remove_random_nonrel",
    #     "remove_random",
    ]

    document_fn = {
        "base": lambda doc, spans: doc,
        "rel": extract_gold_answer,
        "nonrel": remove_gold_answer,
    #    "remove_random_nonrel": remove_random_nonrel,
    #    "remove_random": remove_random,
    }

    results = {
        "qid": qid,
        "docid": docid,
        "rel_chunk_len": rel_chunk_len,
        "doclen": doclen,
        "rel_chunk_prop": rel_chunk_prop,
    }

    for ex in experiments:
        document_text = document_fn[ex](orig_document_text, gold_spans)
        print(f"Formed document for {ex}")
        document_text_s = " ".join(document_text.strip().split())
        prompt = eval(f"build_judge_prompt_{prompt_var}")(
            query_title=query_title,
            query_desc=query_desc,
            query_narr=query_narr,
            document=document_text_s,
        )
        if model_type == "gpt-20b":
            logits_yes, logits_no, max_token = get_yes_no_logprobs_for_gpt(model, tokenizer, prompt, sampling_params)
        else:
            logits_yes, logits_no, max_token = get_yes_no_logits(model, tokenizer, prompt)
            torch.cuda.empty_cache()
            gc.collect()
        results.update(
            {
                f"logits_yes_{ex}": logits_yes,
                f"logits_no_{ex}": logits_no,
                f"final_doclen_{ex}": len(document_text_s),
                f"max_token_{ex}": max_token,
            }
        )

    out.write(json.dumps(results) + "\n")
    out.flush()


device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32

llm = AutoModelForCausalLM("meta-llama/Llama-3.1-8B-Instruct", dtype=dtype, device_map=device)
v = torch.load("steering_vectors.pt", map_location="cpu")[(15, 21578)].to(device, dtype)
layer_idx = 15
coefficient = 4.0
def steering_hook(module, input, output):
    return output * coefficient * v

# Register this hook at layer layer_idx
hook_handle = llm.model.layers[layer_idx].mlp.register_forward_hook(steering_hook)