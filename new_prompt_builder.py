import argparse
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
seed = 42
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

# torch.use_deterministic_algorithms(True)  # raises if a non-deterministic op is hit
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

def load_model(model_type):

    if model_type == "llama-8b":

        model_name = "meta-llama/Llama-3.1-8B-Instruct"

        tokenizer = AutoTokenizer.from_pretrained(
            model_name
        )

        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )

    elif model_type == "qwen-7b":
        model_name = "Qwen/Qwen2.5-7B-Instruct"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(
            model_name, 
            torch_dtype=torch.bfloat16, 
            device_map="auto", 
        )

    elif model_type == "llama-70b":

        model_name = "meta-llama/Llama-3.1-70B-Instruct"
        tokenizer = AutoTokenizer.from_pretrained(
            model_name
        )

        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
        )

        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=quantization_config,
            device_map="auto",
        )

    elif model_type == "qwen-72b":
        model_name = "Qwen/Qwen2.5-72B-Instruct"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        quantization_config = BitsAndBytesConfig(load_in_4bit = True, bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,)
        model = AutoModelForCausalLM.from_pretrained(model_name, quantization_config=quantization_config, device_map="auto", token=True)

    else:
        raise ValueError(
            f"Unknown model type: {model_type}"
        )
        return None, None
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
    """
    Convert sentence list into the prompt representation.
    """
    return "\n".join(
        f"{sentence['id']:03d}: {sentence['text']}"
        for sentence in sentences
    )

def build_prompt(q_desc, q_narr, sentences):

    formatted_doc = format_sentences(sentences)
    prompt = INSTRUCTION.format(
        q_desc=q_desc,
        q_narr=q_narr,
        doc=formatted_doc,
    )

    return prompt.strip()

def generate_output(model, tokenizer, prompt):

    messages = [
        {
            "role": "user",
            "content": prompt,
        }
    ]

    formatted_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(
        formatted_prompt,
        return_tensors="pt",
    )

    # Put inputs on the model's input device.
    inputs = {
        key: value.to(model.device)
        for key, value in inputs.items()
    }

    with torch.inference_mode():

        outputs = model.generate(
            **inputs,
            # max_new_tokens=512,
            max_new_tokens=8192,
            do_sample=False,
            temperature=None,
            top_p=None,
            pad_token_id=tokenizer.eos_token_id,
        )

    # Only decode newly generated tokens.
    generated_tokens = outputs[
        0,
        inputs["input_ids"].shape[1]:
    ]

    output_text = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True,
    )

    return output_text.strip()

# ------------------------------------------------------------
# Main program
# ------------------------------------------------------------
def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--dataset", type=str, required=True, help="Dataset name (e.g., inex-09, inex-10, fira)")
    parser.add_argument("--output_path", type=str, required=True, help="Output path where prompts will be saved")
    parser.add_argument("--query_path", type=str, required=True, help="Query XML path")
    parser.add_argument("--qrel_path", type=str, required=True, help="Qrel path")
    parser.add_argument("--doc_path", type=str, required=True, help="Directory containing document files")
    parser.add_argument("--prompt_type", type=str, required=True, help="Which prompt to use")
    parser.add_argument("--model_type", type=str, required=True, help="Which model to use")
    parser.add_argument("--closed_weight", action="store_true", help="Whether the model uses closed weights")

    args = parser.parse_args()

    # --------------------------------------------------------
    # Step 1: Process queries
    # --------------------------------------------------------

    (
        qid_query_map,
        qid_query_desc_map,
        qid_query_narrative_map,
    ) = process_queries(args.query_path)

    # --------------------------------------------------------
    # Step 2: Build relevant document map from qrels
    # --------------------------------------------------------
    qid_docid_reldocs_map = process_qrels(args.qrel_path)

    # if args.model_type == "llama-8b" or args.model_type == "llama-70b":
    if args.model_type not in ["gemini-3.1-flash-lite"]:
        model, tokenizer = load_model(args.model_type)
    else:
        batch_requests = []
    # if model == None and tokenizer == None:
    #     print("Unsupported model")
    #     exit(1)
    # --------------------------------------------------------
    # Step 3: Generate prompts
    # --------------------------------------------------------

    output_data = []

    print(f"Size of relevant document map: "
        f"{len(qid_docid_reldocs_map)}")

    # TODO: change file name
    output_dir = os.path.dirname(args.output_path)

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    count = 0 
    output_file = open( args.output_path, "a", encoding="utf-8")
    for qid in qid_docid_reldocs_map:

        print(f"Starting QID: {qid}")

        # Same query fields as main_reasoning_model.py
        query = qid_query_desc_map[qid]
        q_narrative = qid_query_narrative_map[qid]

        for docid in qid_docid_reldocs_map[qid]:
            
            # ------------------------------------------------
            # Read document exactly as in main_reasoning_model
            # ------------------------------------------------

            document_path = os.path.join(
                args.doc_path,
                docid + ".txt"
            )

            try:

                with open(document_path, "r", encoding="utf-8"
                ) as doc_file:
                    doc = doc_file.read()

            except FileNotFoundError:

                print(
                    f"Error: document not found: "
                    f"{document_path}"
                )
                continue

            except Exception as e:

                print(f"Error reading {document_path}: {e}")
                continue

            print(f"docid: {docid}")

            # ------------------------------------------------
            # Split document
            # ------------------------------------------------
            sentences = split_document(doc)

            print(
                f"  number of sentences/chunks: "
                f"{len(sentences)}"
            )

            # ------------------------------------------------
            # Build prompt
            # ------------------------------------------------
            prompt = build_prompt(
                q_desc=query,
                q_narr=q_narrative,
                sentences=sentences,
            )

            # Llama inference
            if args.model_type not in ["gemini-3.1-flash-lite"]:
                output_text = generate_output(model, tokenizer, prompt)


            # ------------------------------------------------
            # Store
            # ------------------------------------------------
            # output_data.append({
            #     "qid": qid,
            #     "q_desc": query,
            #     "q_narrative": q_narrative,
            #     "docid": docid,
            #     "doc": doc,
            #     "sentences": sentences,
            #     "prompt_type": args.prompt_type,
            #     "model_type": args.model_type,
            #     "prompt": prompt,
            #     "generated_output": output_text,
            # })

                result = { "qid": qid, "q_desc": query, "q_narrative": q_narrative, "docid": docid, "doc": doc, "sentences": sentences, "prompt_type": args.prompt_type, "model_type": args.model_type, "prompt": prompt, "generated_output": output_text, }
                output_file.write( json.dumps( result, ensure_ascii=False, ) + "\n" )

                output_file.flush()
                # processed.add(qd_pair)

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            else:
                # ------------------------------------------------
                # Create Gemini batch request
                # ------------------------------------------------

                request_obj = {

                    "id": f"{qid}_{docid}",

                    "request": {

                        "system_instruction": {
                            "parts": [
                                {
                                    "text": (
                                        "You are an expert at determining "
                                        "sentence-level relevance of documents "
                                        "to information needs. Follow the "
                                        "instructions in the user prompt exactly."
                                    )
                                }
                            ]
                        },

                        "contents": [
                            {
                                "role": "user",
                                "parts": [
                                    {
                                        "text": prompt
                                    }
                                ]
                            }
                        ],

                        "generationConfig": {
                            "temperature": 0.0,
                            "topP": 1.0,
                            "maxOutputTokens": 8192
                        }
                    }
                }

                batch_requests.append(request_obj)
        print(f"Completed QID: {qid}")
    # --------------------------------------------------------
    # Step 4: Save prompts
    # --------------------------------------------------------

    if args.model_type in ["gemini-3.1-flash-lite"]:
        for req in batch_requests:
            output_file.write(json.dumps(req, ensure_ascii=False) + "\n")
    # TODO : close output_file
    output_file.close()

    # with open(args.output_path, "w", encoding="utf-8") as f:
    #     json.dump(output_data, f, indent=4, ensure_ascii=False)

    print()
    print("=" * 80)
    print(f"Generated prompts: {len(output_data)}")
    print(f"Saved to: {args.output_path}")
    print("=" * 80)

if __name__ == "__main__":
    main()