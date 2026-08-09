import torch


def build_judge_prompt(
    query_title, query_desc, query_narr, document, prompt_file="./prompts/prompt1"
):
    with open(prompt_file) as f:
        template = f.read()

    prompt = template.format(
        query_title=query_title,
        query_desc=query_desc,
        query_narr=query_narr,
        document=document,
    ).strip()

    return prompt


def yes_no_probs_and_entropy(yes_logits, no_logits):
    """
    yes_logits: list or 1D tensor of logits for Yes surface forms
    no_logits:  list or 1D tensor of logits for No surface forms

    Returns a dict with:
      - p_yes, p_no
      - yes_entropy (conditional entropy within Yes)
      - no_entropy  (conditional entropy within No)
      - binary_entropy (entropy over Yes/No)
      - log_odds_yes
    """

    yes_logits = torch.tensor(yes_logits, dtype=torch.float64)
    no_logits = torch.tensor(no_logits, dtype=torch.float64)

    # --- Aggregate mass via log-sum-exp ---
    logZ_yes = torch.logsumexp(yes_logits, dim=0)
    logZ_no = torch.logsumexp(no_logits, dim=0)

    # --- Binary normalization ---
    log_denom = torch.logsumexp(torch.stack([logZ_yes, logZ_no]), dim=0)

    p_yes = torch.exp(logZ_yes - log_denom)
    p_no = torch.exp(logZ_no - log_denom)

    # --- Log-odds (useful for analysis) ---
    log_odds_yes = logZ_yes - logZ_no

    # --- Conditional entropy within Yes ---
    # This measures how spread out the Yes probability is among Yes variants.
    # For example, if almost all Yes mass is on " Yes", entropy is low.
    # If Yes mass is spread across "Yes", " yes", "YES", etc., entropy is higher.
    # This is conditional entropy within the Yes group.
    yes_log_probs = yes_logits - logZ_yes
    yes_probs = torch.exp(yes_log_probs)
    yes_entropy = -torch.sum(yes_probs * yes_log_probs)

    # --- Conditional entropy within No ---
    # Similar idea with no variants
    # It tells you whether the No mass is concentrated on one No spelling/token form or spread across many.
    no_log_probs = no_logits - logZ_no
    no_probs = torch.exp(no_log_probs)
    no_entropy = -torch.sum(no_probs * no_log_probs)

    # --- Binary entropy ---
    # This measures uncertainty between Yes and No.
    # If the model is very confident:p_yes = 0.99, p_no = 0.01 -> binary entropy is low
    # if the model is unsure: p_yes = 0.5 and p_no = 0.5 => binary entropy is high. The 1e-12 is added to avoid log(0).
    binary_entropy = -(
        p_yes * torch.log(p_yes + 1e-12) + p_no * torch.log(p_no + 1e-12)
    )

    return {
        "p_yes": p_yes.item(),
        "p_no": p_no.item(),
        "yes_entropy": yes_entropy.item(),
        "no_entropy": no_entropy.item(),
        "binary_entropy": binary_entropy.item(),
        "log_odds_yes": log_odds_yes.item(),
    }


def get_yes_no_logits(model, tokenizer, prompt):
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits[0, -1, :]  # Get logits for next token

    def word_logits(word):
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

        return [logits[t].item() for t in token_ids if t < logits.shape[0]]

    logits_yes = word_logits("Yes")
    logits_no = word_logits("No")

    max_token = tokenizer.decode(logits.argmax().item())

    return logits_yes, logits_no, max_token

