# TODO compute all the metrics one by one...
# lexical based metric 
# LLM based metrics
# Essentially gota relDocs er jonyo 5 ta metric er output
# Ablation: length wise ekta plot kora jete pare

# Problem: text e besi generate hoche with .."### \nExample.."
# TODO 1: eta chop off >>> DONE
# TODO 2: Check if the generated sequence lie within the content or not  >>> DONE
# TODO 3: Measure the overlap between generated sequence and explanation provided by QREL  >>> in progress
# TODO 4: Total number of relevant documents in the folder is not same as of the number of reldocs in QREL

from collections import Counter

from utils_old import maximal_common_sequences_with_char_offsets

# from nltk.translate.bleu_score import sentence_bleu
# import evaluate



def bleu_score(generated_output, ground_truth):
    """Compute BLEU score between Generated Explantion and Reference Explanation"""
    bleu = evaluate.load('bleu')
    try:
        bleu_output = bleu.compute(predictions=generated_output, references=ground_truth)
    except ZeroDivisionError:
        bleu_output = 0
    return bleu_output

def rouge_score(generated_output, ground_truth):
    """Compute Rouge score between Generated Explantion and Reference Explanation"""
    rouge = evaluate.load('rouge')
    try:
        rouge_output = rouge.compute(predictions=generated_output, references=ground_truth)
    except ZeroDivisionError:
        rouge_output = 0
    return rouge_output

def bert_score(generated_output, ground_truth):
    """Compute BERT score between Generated Explantion and Reference Explanation"""
    bertscore = evaluate.load('bertscore')
    bertscore_output = bertscore.compute(predictions=generated_output, references=ground_truth, lang="en")
    
    return bertscore_output

def precision(generated_explanation, ground_truth_explanation):
    """ Precision score between Generated response and Human annotated ground truth explanation (Bag of words [bow] based approach)"""
    
    relevant_explanation = Counter(generated_explanation.split()) & Counter(ground_truth_explanation.split())
    # print(relevant_explanation)
    if len(generated_explanation.split()) == 0:
        return 0
    precision_score = sum(relevant_explanation.values()) / len(generated_explanation.split())
    return precision_score

def compute_intersection(ground_truth_explanation, generated_explanation): 
    
    len_of_match = 0 
    for match in maximal_common_sequences_with_char_offsets(ground_truth_explanation, generated_explanation):
        # print(f"length : {match['char_pos1'][1] - match['char_pos1'][0]}")
        len_of_match += match['char_pos1'][1] - match['char_pos1'][0]
        # print(match)
    
    return len_of_match

def precision_new(generated_explanation, ground_truth_explanation):
    """ Precision score between Generated response and Human annotated ground truth explanation
        This measure is computed with matching the longest match b/w generated response and ground truth.
    """

    len_of_match = compute_intersection(ground_truth_explanation, generated_explanation)
    # print(f"#relevant retrieved : {len_of_match}")
    # print(f"#relevant information : {len(ground_truth_explanation)}")
    # print(f"#retrieved information : {len(generated_explanation)}")

    if len(generated_explanation) == 0:
        return 0
    precision_score = len_of_match / len(generated_explanation)
    
    return precision_score

def recall(generated_explanation, ground_truth_explanation):
    """ Recall score between Generated response and Human annotate ground truth explanation (Bag of words [bow] based approach)"""
    relevant_explanation = Counter(generated_explanation.split()) & Counter(ground_truth_explanation.split())
    if len(ground_truth_explanation.split()) == 0:
        return 0
    recall_score = sum(relevant_explanation.values()) / len(ground_truth_explanation.split())
    return recall_score

def recall_new(generated_explanation, ground_truth_explanation):
    """ Recall score between Generated response and Human annotated ground truth explanation
        This measure is computed with matching the longest match b/w generated response and ground truth.
    """
    len_of_match = compute_intersection(ground_truth_explanation, generated_explanation)
    
    # print(f"#relevant retrieved : {len_of_match}")
    # print(f"#relevant information : {len(ground_truth_explanation)}")
    # print(f"#retrieved information : {len(generated_explanation)}")
    
    if len(generated_explanation) == 0:
        return 0
    recall_score = len_of_match / len(ground_truth_explanation)
    return recall_score


def main():
    # small test cases
    ground_truth = "Uncategorized pages The Nobel Laureate Meetings at Lindau is a scientific conference held yearly in Lindau , Germany , inviting Nobel prize winners to present to and interact with young researchers from all over the world."
    generated_explanation = "The Nobel Laureate Meetings at Lindau is a scientific conference held yearly in Lindau , Germany , inviting Nobel prize winners to present to and interact with young researchers from all over the world."

    print(f"BERT Score: {bert_score([generated_explanation], [ground_truth])}")
    print(f"ROUGE Score: {rouge_score([generated_explanation], [ground_truth])}")
    print(f"BLEU Score: {bleu_score([generated_explanation], [ground_truth])}")
    print(f"Precision Score: {precision(generated_explanation, ground_truth)}")
    print(f"Recall Score: {recall(generated_explanation, ground_truth)}")


if __name__ == "__main__":
    main()
