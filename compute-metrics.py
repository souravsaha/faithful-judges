# Compute for each query evaluation measures
# Average measure for the entire query set

import argparse, json, csv
from utils_old import extract_gold_answer
from eval import bert_score, rouge_score, bleu_score, recall, precision, recall_new, precision_new
import re
def generated_output(item):
    output = item["generated_output"]
    try:
        labels = json.loads(output)
    except json.JSONDecodeError:
        print("Warning: Incomplete JSON detected. Attempting recovery...")

        # Extract complete {"id": ..., "label": ...} objects
        matches = re.findall(
            r'\{\s*"id"\s*:\s*(\d+)\s*,\s*"label"\s*:\s*([01])\s*\}',
            output
        )

        labels = [
            {
                "id": int(id_),
                "label": int(label)
            }
            for id_, label in matches
        ]

        print(f"Recovered {len(labels)} labels.")

    # Make sure the parsed output is a list
    if not isinstance(labels, list):
        print("Generated output is not a list. Ignoring.")
        return None

    label_map = {}

    for x in labels:
        # Ignore malformed entries without an id
        if not isinstance(x, dict):
            continue

        if "id" not in x:
            print(f"Ignoring entry without id: {x}")
            continue

        # Support both "label" and erroneous "test"
        if "label" in x:
            label = x["label"]
        elif "test" in x:
            label = x["test"]
        else:
            # No label/test -> ignore this entry
            print(f"Ignoring entry without label/test: {x}")
            continue

        label_map[x["id"]] = label

    # Select sentences with label 1, preserving original order
    relevant_sentences = [
        sentence["text"]
        for sentence in item["sentences"]
        if label_map.get(sentence["id"], 0) == 1
    ]

    # Combine into one paragraph
    paragraph = " ".join(relevant_sentences)

    return paragraph

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--qrel_path", type = str, help = "Qrel path")
    parser.add_argument("--output_json_path", type = str, help = "Json input path")
    parser.add_argument("--doc_file_path", type = str, help = "Document file path")
    parser.add_argument("--per_query_flag", action="store_true", help="A boolean flag for per query analysis")
    parser.add_argument("--save_per_query_result", type = str, help= "Path to store per query result")

    args = parser.parse_args()
    qrel_path = str(args.qrel_path)
    output_json_path = str(args.output_json_path)
    doc_file_path = str(args.doc_file_path)
    per_query_flag = args.per_query_flag
    save_per_query_result = str(args.save_per_query_result)

    with open(qrel_path, "r") as f:
        content = f.readlines()
    map_qid_docid_explanation_chunks = {}

    for i, line in enumerate(content):
        qid, _, docid, rel_chunk_length, doclen, *rest = line.split()
        if int(rel_chunk_length) > 0:
            explanation_chunk = " ".join(rest[1:])

            key = qid, docid
            map_qid_docid_explanation_chunks[key] = explanation_chunk
        
    # print(f"qid\tdocid\tbert-f1\tbleu\trouge-1\trouge-2\trouge-l")
    print(f"qid\tdocid\tdoclen\trel-chunk-len\tgen-chunk-len\tprecision\trecall")
    count = 0
    avg_bleu_score = 0.0
    avg_rougeL_score = 0.0
    avg_precision_score = 0.0
    avg_recall_score = 0.0

    with open(output_json_path, "r", encoding="utf-8") as f:

        for line in f:

            line = line.strip()

            item = json.loads(line)

            print("\n" + "=" * 100)
            qid = item['qid']
            docid = item['docid']
            print(f"QID  : {item['qid']}")
            print(f"DOCID: {item['docid']}")
            print("=" * 100)

            key = (qid, docid)
            if key in map_qid_docid_explanation_chunks:
                explanation_chunk = map_qid_docid_explanation_chunks[key] 

                doc_file = doc_file_path + docid + ".txt"
                # print(doc_file)
                gold_ans = extract_gold_answer(explanation_chunk, doc_file)

                generated_explanation = generated_output(item)
                print("GENERATED EXPLANATION")
                print(f"{generated_explanation}")
                if generated_explanation == None:
                    continue
                print("=" * 80)

                precision_score_m = precision_new(generated_explanation, gold_ans)
                recall_score_m = recall_new(generated_explanation, gold_ans)

                count = count + 1
                # print(f"{qid}\t{docid}\t{len(doc_content)}\t{len(gold_ans)}\t{len(generated_explanation)}\t{precision_score_m}\t{recall_score_m}")
                print(f"{qid}\t{docid}\t{len(gold_ans)}\t{len(generated_explanation)}\t{precision_score_m}\t{recall_score_m}")
                avg_precision_score += precision_score_m
                avg_recall_score += recall_score_m 

            print("\nQUERY:")
            print(item["q_desc"])

            print("\nNARRATIVE:")
            print(item["q_narrative"])

            # print("\nSENTENCES:")
            # for sentence in item["sentences"]:
            #     print(
            #         f"{sentence['id']:03d}: "
            #         f"{sentence['text']}"
            #     )

            # print("\nGENERATED OUTPUT:")
            # print(item["generated_output"])

    if count != 0:   
        avg_bleu_score = avg_bleu_score / count
        avg_rougeL_score = avg_rougeL_score / count
        avg_precision_score = avg_precision_score / count 
        avg_recall_score = avg_recall_score / count
    print(f"Avg BLEU score: {avg_bleu_score:>.4f}")
    print(f"Avg ROUGE-L score: {avg_rougeL_score:>.4f}")
    print(f"Avg Precision score: {avg_precision_score:>.4f}")
    print(f"Avg Recall score: {avg_recall_score:>.4f}")
    print(f"Computed for : {count} many data points")
    # if per_query_flag == True:
    #     save_per_query_result_path = save_per_query_result + "/per-q-results.csv"
    #     per_query_result_file = open(save_per_query_result_path, "w", newline="")

    #     writer = csv.writer(per_query_result_file)
    #     writer.writerow(["QID", "Precision", "Recall"])

    #     print("************ Per Query Analysis ************")
    #     qid_docid_reldocs_map, qid_docid_nonreldocs_map = read_q_d_map(qrel_path)
    #     for qid in qid_docid_reldocs_map:
    #         precision_score, recall_score = 0.0, 0.0

    #         for docid in qid_docid_reldocs_map[qid]:
    #             key = qid, docid
    #             generated_explanation = ""
    #             if key in map_qid_docid_obj:
    #                 generated_explanation = map_qid_docid_obj[key]["generated_explanation"]
    #                 doc_file = doc_file_path + docid + ".txt"
    #                 explanation_chunk = map_qid_docid_explanation_chunks[key]
    #                 gold_ans = extract_gold_answer(explanation_chunk, doc_file)
    #                 # precision_score += precision(generated_explanation, gold_ans)
    #                 # recall_score += recall(generated_explanation, gold_ans)

    #                 precision_score += precision_new(generated_explanation, gold_ans)
    #                 recall_score += recall_new(generated_explanation, gold_ans)

    #         # print(f"qid: {qid}: avg. precision {precision_score/len(qid_docid_reldocs_map[qid])} avg. recall {recall_score/len(qid_docid_reldocs_map[qid])}") 
    #         p = precision_score/len(qid_docid_reldocs_map[qid])
    #         r = recall_score/len(qid_docid_reldocs_map[qid])
    #         writer.writerow([qid, p, r])
    # per_query_result_file.close()

if __name__ == '__main__':
    main()