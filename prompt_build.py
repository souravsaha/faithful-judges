# THE ONLY DIFFERENCE IN variation1 and variation2 is the newline after "Answer with exactly one word as your first token:"

def build_judge_prompt_variation1(query_title, query_desc, query_narr, document):
    return f"""You are an expert relevance judge for information retrieval evaluation.
 
Your task is to determine whether the document is relevant to the user's search by assessing whether it contains specific information that directly addresses the user's information need.
 
Web page content:
-BEGIN WEB PAGE CONTENT-
{document}
-END WEB PAGE CONTENT-
 
Query description:
"{query_desc}"
 
User intent (narrative):
"{query_narr}"
 
Judging guidance:
- Answer "Yes" if the document contains specific information that directly addresses or satisfy the user's intent.
- Answer "No" if the document is not relevant, or only provides topically related content that does not substantively address the user's need.
 
Answer with exactly one word as your first token:
Yes or No
 
Your answer:
""".strip()

def build_judge_prompt_variation2(query_title, query_desc, query_narr, document):
    return f"""You are an expert relevance judge for information retrieval evaluation.

Your task is to determine whether the document is relevant to the user's search by assessing whether it contains specific information that directly addresses the user's information need.

Web page content:
-BEGIN WEB PAGE CONTENT-
{document}
-END WEB PAGE CONTENT-

Query description:
"{query_desc}"

User intent (narrative):
"{query_narr}"

Judging guidance:
- Answer "Yes" if the document contains specific information that directly addresses or satisfy the user's intent.
- Answer "No" if the document is not relevant, or only provides topically related content that does not substantively address the user's need.

Answer with exactly one word as your first token: Yes or No

Your answer:
""".strip()
