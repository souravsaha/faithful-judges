import csv
import json
import difflib
import re
"""
SAMPLE QREL FILE
2009001 Q0 3260094 4213 4436 144 144:4213 
2009001 Q0 21201 24903 33106 137 137:542 704:1871 2578:2506 5089:19984 
2009001 Q0 52502 23232 39116 197 197:2085 2287:21147 
2009001 Q0 19653466 16901 30413 288 288:2150 2458:14751 
2009001 Q0 1104882 0 35870 
ONCE DONE REMOVE IT
"""
import os
import random
import numpy as np
# import torch
from retry import retry
from openai import OpenAI
import openai
from dotenv import load_dotenv
load_dotenv()

@retry(tries=3, delay=0.1)
def run_deepseek(prompt, max_new_tokens, model_type):
    client = OpenAI(
        api_key=os.getenv("DEEPSEEK_API_KEY"), base_url="https://api.deepseek.com"
    )
    response = client.chat.completions.create(
        # model="deepseek-reasoner",
        model=model_type,
        # messages=[
        #     {"role": "system", "content": "You are an expert at extracting relevant information from documents based on specific queries. Extract the relevant parts of the document that match the query, following the pattern shown in the examples."},
        #     {"role": "user", "content": prompt}
        # ],
        messages=[
            {"role": "system", "content": "You are an expert at determining sentence-level relevance of documents to information needs. Follow the instructions in the user priompt exactly."},
            {"role": "user", "content": prompt}
        ],
        extra_body = {"thinking": {"type": "disabled"}},

        stream=False,
        max_tokens=8192,
        temperature=0.0,
        top_p = 1,
        # max_tokens=max_new_tokens
    )
    
    #print("Reasoning steps:", response.choices[0].message.reasoning_content)
    #print(f"response {response}")
    # print("Final answer:", response.choices[0].message.content)

    return response.choices[0].message.content

@retry(tries=3, delay=0.1)
def run_gpt(prompt, max_new_tokens, model_type):

    client = OpenAI(
        api_key=os.getenv("OPENAI_API_KEY")
        # api_key=os.getenv("OPENAI_API_KEY_NEW")
    )
    messages = [
        {"role": "system", "content": "You are an expert at extracting relevant information from documents based on specific queries. Extract the relevant parts of the document that match the query, following the pattern shown in the examples."},
        {"role": "user", "content": prompt},
    ]

    try :
        response = client.chat.completions.create(
            # model="gpt-5-mini",
            # model="gpt-4-mini"
            model=model_type,
            messages=messages,
            max_completion_tokens=8192,
            top_p=1,
            temperature=0,
            # presence_penalty=0,
        )
        # output = (
        #     response.choices[0].message.content.lower()
        #     if response.choices[0].message.content 
        #     else ""
        # )
        output = response.choices[0].message.content
            
    except openai.BadRequestError as e:
        print(f"Encountered {e} for prompt")
        output = ""
    return output


def set_seed(seed: int = 42):
    # Python random
    random.seed(seed)
    
    # NumPy
    np.random.seed(seed)
    
    # PyTorch (CPU & CUDA)
    # torch.manual_seed(seed)
    # torch.cuda.manual_seed(seed)
    # torch.cuda.manual_seed_all(seed) # for multi-GPU
    
    # Ensures deterministic behavior
    #torch.backends.cudnn.deterministic = True
    #torch.backends.cudnn.benchmark = False
    
    # Optional: make Hugging Face Transformers deterministic
    try:
        from transformers import set_seed as hf_set_seed
        hf_set_seed(seed)
    except ImportError:
        pass

    # Set environment variables (sometimes needed)
    os.environ["PYTHONHASHSEED"] = str(seed)

def read_q_d_map(qrel_path):
    qid_docid_reldocs_map, qid_docid_nonreldocs_map = {}, {}

    with open(qrel_path, 'r') as q_file:
        # Read qrel file
        for line in q_file:
            q_line = line.split()
            
            qid = q_line[0]
            docid = q_line[2]
            rel_chunk = int(q_line[3])
            
            if rel_chunk > 0:
                if qid not in qid_docid_reldocs_map:
                    qid_docid_reldocs_map[qid] = []
                
                qid_docid_reldocs_map[qid].append(docid)

            else:
                if qid not in qid_docid_nonreldocs_map:
                    qid_docid_nonreldocs_map[qid] = []
                
                qid_docid_nonreldocs_map[qid].append(docid)
    
    return qid_docid_reldocs_map, qid_docid_nonreldocs_map


def find_nearest_word(content, offset, direction):
    if offset == 0:
        return 0
    elif offset >= len(content) -1:
        return len(content)-1

    if direction == "left":

        while content[offset].isalnum():            
            if offset <= 0:
                return 0
            offset = offset - 1

    elif direction == "right":
        while content[offset].isalnum():
            if offset >= len(content)-1:
                return offset
            offset = offset + 1
    return offset


def extract_gold_answer(span_tokens, document_file):
    """ Given span_token (last part of the qrel 191:3251 3447:1458 4905:761)
        document content
        Return: Explanation chunk
    """
    explanation_content = ""
    # offsets = []
    # offsets_length = []
    
    ### TO try: whether it's string offset or not
    with open(document_file, "r") as f:
        content = f.read()

    for token_pair in span_tokens.split():
        offset, length = token_pair.split(":")
        ### TO try:  
        start = int(offset)
        end = int(offset) + int(length)
        # print(f"normal start and end {start} : {end}")
        start = find_nearest_word(content, start, direction="left")
        # print(f"start after nearest: {start}")
        end = find_nearest_word(content, end, direction="right")
        # print(f"after nearest start and end {start} : {end}")

        explanation_content += content[start:end]
        # print(f"Starting offset {content[start:end]}")
        # #exit(1)
        # offsets.append(offset)
        # offsets_length.append(length)
    
    # with open(document_file, "rb") as f:
    #     for i, offset in enumerate(offsets):
    #         f.seek(int(offset))
    #         chunk = f.read(int(offsets_length[i]))
    #         explanation_content += chunk.decode("utf-8", errors="replace")

    # print(f"explanation content: {explanation_content}")

    
    return explanation_content


def tokenize_with_offsets(text):
    """
    Splits text into words and returns a list of (word, start_char, end_char).
    Uses regex so punctuation is kept as separate tokens if needed.
    """
    tokens = []
    # for match in re.finditer(r'\S+', text):
    #     word = match.group()
    #     start, end = match.span()
    #     tokens.append((word, start, end))
    # return tokens
    pattern = r"\w+|[^\w\s]"
    for match in re.finditer(pattern, text):
        token = match.group()
        start, end = match.span()
        # keep only actual words
        if re.match(r"^\w+$", token):
            tokens.append((token, start, end))
    return tokens

def maximal_common_sequences_with_char_offsets(text1, text2, min_len=2):
    """
    Computes maximal common sequence between Ground truth explanation and Generation response
    Args: 
        Text1 : Ground truth explanation / Source
        Text2 : Generated Response / Target
    Returns:
        list: a list of matched keywords with starting and ending offset 
    """
    # Tokenize both texts with char offsets
    tokens1 = tokenize_with_offsets(text1)
    tokens2 = tokenize_with_offsets(text2)

    # print(tokens1)
    # print(tokens2)

    words1 = [w for w, _, _ in tokens1]
    words2 = [w for w, _, _ in tokens2]

    matcher = difflib.SequenceMatcher(None, words1, words2)
    matches = []

    for block in matcher.get_matching_blocks():
        if block.size >= min_len:
            seq_words = words1[block.a:block.a + block.size]
            seq_text = " ".join(seq_words)

            # Map word indices back to char offsets
            start1 = tokens1[block.a][1]
            end1   = tokens1[block.a + block.size - 1][2]

            start2 = tokens2[block.b][1]
            end2   = tokens2[block.b + block.size - 1][2]

            matches.append({
                "sequence": seq_text,
                "char_pos1": (start1, end1),
                "char_pos2": (start2, end2)
            })

    # Deduplicate and keep only maximal sequences
    matches_sorted = sorted(matches, key=lambda m: -(m["char_pos1"][1]-m["char_pos1"][0]))
    maximal = []
    for m in matches_sorted:
        if not any(m["sequence"] in other["sequence"] for other in maximal):
            maximal.append(m)

    maximal_sorted = sorted(matches, key=lambda m: m["char_pos1"][0])
    return maximal_sorted



class Prompt():
    # TODO move to init function 
    def gen_prompt(self, query, doc, q_desc, label):
        prompt_file_name = ""
        if label == 1: 
            prompt_file_name = 'prompts/prompt'
        elif label == 0: 
            prompt_file_name = 'prompts/only-prompt'
        elif label == 3: # this is for exemplar-2 [last queries]
            prompt_file_name = 'prompts/prompt-last-six'
        elif label == 4: # this is for exemplar-3 [middle queries]
            prompt_file_name = 'prompts/prompt-middle-different-set'
        with open(prompt_file_name) as f:
            prompt_text = f.readlines()
        
        prompt_text.append('\n\nQuery: ' + query)
        prompt_text.append('\n\nNarrative of the Query: ' + q_desc)
        prompt_text.append('\n\nDocument: ' + doc)
        
        #if label == '0':
        #    prompt_text.append('\n\nFinal Answer: The document is not relevant to the query')
        #else:
        #    prompt_text.append('\n\nFinal Answer: The document is relevant to the query')
        prompt_text.append('\n\nExplanation: ')
        
        return ''.join(prompt_text)

def postprocess_explanation_op(explanation_output : str):
    """ Post process generated output from in-context learning"""
    pattern = "### \n"
    explanation_output = explanation_output.split(pattern)[0]

    return explanation_output

def content_in_doc_boundary(explanation_output : str, doc_content : str):
    """ Check if the generated explanation lies within the document or not? """    
    explanation_output = explanation_output.strip("\n")
    first_word = explanation_output.split()[0]
    doc_content_list = doc_content.split()
    pos = doc_content_list.index(first_word)
    # if the first word is not present in the document content
    if pos == -1:
        return -1 
    else:
        current_pos = pos
        print(f"current pos: {current_pos}")
        for word in explanation_output.split()[1:]:
            # print(f"word: {word}")
            # print(f"doc_content_list : {doc_content_list}")
            pos = pos + 1            
            if doc_content_list[pos] != doc_content_list[current_pos + 1]:
                return 0   
            current_pos = pos         
    return 1


def main():
    # Run small test cases
    # span = "124:11553 11685:11346"
    # span = "178:231 423:807"
    # file_name = "data/in-context-samples/rel/19455403.txt"
    # explan_content = extract_gold_answer(span, file_name)
    # print(f"Explanation content : {explan_content}")

    doc_content = "Uncategorized pages The Nobel Laureate Meetings at Lindau is a scientific conference held yearly in Lindau , Germany , inviting Nobel prize winners to present to and interact with young researchers from all over the world."
    generated_explanation = "The Nobel Laureate Meetings at Lindau is a scientific conference held yearly in Lindau , Germany , inviting Nobel prize winners to present to and interact with young researchers from all over the world."

    print(f"generated explanation lies within the document? {content_in_doc_boundary(generated_explanation, doc_content)}")

    # Example usage
    text1 = "I have two text passages. The two passages share some parts."
    text2 = "The two passages are not identical, but they share some parts in common."

    # source = extract_gold_answer("4:11878", "data/in-context-samples-new/rel/65847.txt")
    source = extract_gold_answer("20832:40", "data/in-context-samples-new/rel/32603.txt")
    # with open("data/result-analysis/new-data-op/inex2009-2009012.json") as file:
    with open("data/result-analysis/new-data-op/inex2009-2009065-after-seed-2.json") as file:
        data = json.load(file)
    target = data[0]["generated_explanation"]
    len_of_match = 0 
    print(f"ground_truth: {source}")
    target = postprocess_explanation_op(target)
    print(f"generated response: {target}")
    for match in maximal_common_sequences_with_char_offsets(source, target):
        print(f"length : {match['char_pos1'][1] - match['char_pos1'][0]}")
        len_of_match += match['char_pos1'][1] - match['char_pos1'][0]
        print(match)

    print(f"#relevant retrieved : {len_of_match}")
    print(f"#relevant information : {len(source)}")
    print(f"#retrieved information : {len(target)}")

    print(f"precision: {len_of_match / len(target)}")
    print(f"recall: {len_of_match / len(source)}")

if __name__ == "__main__":
    main()
