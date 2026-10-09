""" Run as python3 parse_results.py <batch_output.jsonl> <where_you_want_to_save>"""
from utils import process_queries, split_document
import json
import argparse
parser = argparse.ArgumentParser()
parser.add_argument("--query_path", type = str, help = "Query path")
parser.add_argument("--doc_path", type = str, help = "Document content path")
parser.add_argument("--batch_op", type = str, help = "batched content output path")
# parser.add_argument("--llama_op", type = str, help = "llama output path")
parser.add_argument("--output_path", type = str, help = "output path where you want to store")
parser.add_argument("--model", type = str, help = "choose if you are using gemini / openai")
parser.add_argument("--relevance", type = str, help = "mentioned whether relevant or non-relevant")

args = parser.parse_args()
qid_query_map, qid_query_desc_map, qid_query_narrative_map = process_queries(args.query_path)

# results = []

batch_output_result = args.batch_op
output_filename = args.output_path + "/sampled-parse-op.json"

op_file = open(output_filename, "a", encoding="utf-8")


with open(batch_output_result, "r") as f:
    for line in f:
        obj = json.loads(line)

        if args.model == "openai":
            custom_id = obj["custom_id"]
            output = obj["response"]["body"]["choices"][0]["message"]["content"]

            qid = custom_id.split("_")[0]
            docid = custom_id.split("_")[1]
        elif args.model == "gemini":
            custom_id = obj.get("id")
            try:
                output = obj["response"]["candidates"][0]["content"]["parts"][0]["text"]
            except (KeyError, IndexError):
                # Useful in case a specific request in the batch failed
                output = "[Error: No response generated]"
            qid = custom_id.split("_")[0]
            # if args.relevance == "non-rel":
            #     docid = custom_id.split("_")[1]
            #     rank = custom_id.split("_")[2]

            # # qid = custom_id.split("_")[0]
            # # Note: Ensure your docid splitting matches how you saved it in the request gen!
            # else :
            #     docid = "_".join(custom_id.split("_")[1:])
            docid = "_".join(custom_id.split("_")[1:])

        query = qid_query_map[qid]
        query_desc = qid_query_desc_map[qid]
        query_narrative = qid_query_narrative_map[qid]
        
        document_path = args.doc_path + "/" + docid + ".txt"

        try: 
            with open(document_path, 'r') as doc_file:
                doc = doc_file.read()
        except FileNotFoundError:
            print(document_path)
            print("Error the specified file not found")
        except Exception as e:
            print(f"An unexpected error occured {e}")
        # exit(1)

        sentences = split_document(doc)
        # TODO : added just for sanity check
        # key = (qid, docid)

        result = {
            "qid": qid,
            "q_desc": query_desc,
            "q_narrative": query_narrative,
            "docid": docid,
            "doc": doc,
            "sentences": sentences,
            "generated_output": output,
            # **({"rank": rank} if args.relevance == "non-rel" else {})
        }

        op_file.write(json.dumps(result, ensure_ascii=False) + "\n")
        op_file.flush()

op_file.close()