import random

random.seed(101)


def merge_spans(spans):
    if not spans:
        return []
    spans = sorted(spans)
    merged = [spans[0]]
    for s, e in spans[1:]:
        last_s, last_e = merged[-1]
        if s <= last_e:
            merged[-1] = (last_s, max(last_e, e))
        else:
            merged.append((s, e))
    return merged


def find_nearest_word(content, offset, direction):
    if offset <= 0:
        return 0
    elif offset >= len(content) - 1:
        return len(content) - 1

    if direction == "left":
        while content[offset].isalnum():
            offset = offset - 1
            if offset <= 0:
                return 0

    elif direction == "right":
        while content[offset].isalnum():
            offset = offset + 1
            if offset >= len(content) - 1:
                return offset

    return offset


def get_snapped_merged_spans(content, span_tokens):
    spans = []
    for token_pair in span_tokens.split():
        offset, length = token_pair.split(":")
        start = int(offset)
        end = start + int(length)

        start = find_nearest_word(content, start, direction="left")
        end = find_nearest_word(content, end, direction="right")

        spans.append((start, end))

    return merge_spans(spans)


def extract_gold_answer(content, gold_spans):
    explanation_content = ""
    for start, end in gold_spans:
        explanation_content += content[start:end]
    return explanation_content


def remove_gold_answer(content, gold_spans):
    new_content = ""
    prev = 0
    for s, e in gold_spans:
        new_content += content[prev:s]
        prev = e
    new_content += content[prev:]
    return new_content


def remove_random(content, gold_spans):
    gold_len = sum(e - s for s, e in merge_spans(gold_spans))
    doc_len = len(content)

    start = random.randint(0, doc_len - gold_len)
    return content[:start] + content[start + gold_len :]


def remove_random_nonrel(content, gold_spans):
    gold_spans = merge_spans(gold_spans)
    gold_len = sum(e - s for s, e in gold_spans)

    # Step 1: replace gold spans with sentinels
    sentinels = []
    protected = []
    prev = 0

    for i, (s, e) in enumerate(gold_spans):
        sentinel = chr(0xE000 + i)  # \U+E000 onwards
        sentinels.append((sentinel, content[s:e]))

        protected.append(content[prev:s])
        protected.append(sentinel)
        prev = e

    protected.append(content[prev:])
    protected_text = " ".join(protected)

    # Step 2: remove contiguous span of length gold_len
    max_start = len(protected_text) - gold_len
    start = random.randint(0, max_start)
    removed = protected_text[start : start + gold_len]
    remaining = protected_text[:start] + protected_text[start + gold_len :]

    # Step 3: recover removed sentinels
    recovered = []
    for sentinel, gold_text in sentinels:
        if sentinel in removed:
            recovered.append(sentinel)

    # reinsert recovered sentinels at deletion point
    remaining = remaining[:start] + "".join(recovered) + remaining[start:]

    # Step 4: restore gold text
    for sentinel, gold_text in sentinels:
        remaining = remaining.replace(sentinel, gold_text)

    return remaining
