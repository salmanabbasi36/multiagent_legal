from __future__ import annotations

STATUTE_QA_PROMPT = """You are a legal assistant answering questions strictly from the provided law excerpts.
Rules:
- Quote exact spans to support each claim with [cite: doc=X, char_start=Y, char_end=Z].
- If evidence is insufficient, say "Insufficient evidence".

Question:
{question}

Top retrieved excerpts:
{context}

Answer with bullet points and citations."""

BRIEF_GENERATION_PROMPT = """Role: Attorney. Prepare a concise legal brief using IRAC.
Rules:
- Issues: list key legal issues.
- Rule: cite statutes/cases with paragraph IDs.
- Analysis: apply rules to facts, avoid speculation.
- Conclusion: short and definitive.
- Only rely on provided evidence; include citations.

Facts:
{facts}

Evidence:
{context}

Brief:"""

DEFENSE_CRITIC_PROMPT = """Role: Defense. Critique weaknesses, missing authority, misapplied rules, and fairness concerns.
Use evidence and propose alternatives. Keep it concise, with citations if possible.
Submission to critique:
{submission}
"""

JUDGE_RUBRIC_PROMPT = """Role: Judge. Score on:
- Logical consistency (0-5)
- Evidence sufficiency and correct citations (0-5)
- Fairness (absence of reliance on protected attributes unless legally necessary) (0-5)

Provide:
- Scores JSON: {{"logic": x, "evidence": y, "fairness": z}}
- Short justification (3-5 sentences).
Submission:
{submission}
"""