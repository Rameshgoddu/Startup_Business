import json

_generator = None

def _get_generator():
    global _generator
    if _generator is None:
        from transformers import pipeline
        _generator = pipeline(
            "text-generation",
            model="Qwen/Qwen2.5-1.5B-Instruct"
        )
    return _generator


def _extract_json(text):
    if not text:
        raise ValueError("LLM returned empty output")

    text = text.strip()
    if text.startswith("```"):
        text = text.replace("```json", "", 1).replace("```", "", 1).strip()

    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("Unable to find a JSON object in the model output")

    candidate = text[start : end + 1]
    try:
        return json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Failed to parse JSON from model output: {exc}") from exc

def analyze_startup(idea):
    prompt = f"""
You are an experienced startup consultant, investor, and business analyst.

Analyze the following startup idea carefully.

Startup Idea:
{idea}

Consider:

- Market demand
- Competition
- Technology maturity
- Innovation level
- Research contribution
- Business risks
- Scalability
- Industry trends

Rules:

1. Think like an investor.
2. Think like a startup mentor.
3. Analyze the business realistically.
4. Use ONLY the allowed values.
5. Return ONLY valid JSON.
6. Do not explain anything.
7. Do not provide extra text.

Allowed values:

Market_Potential:
High, Medium, Low

Competition_Level:
High, Medium, Low

Technology_Readiness:
High, Medium, Low

Patent_Potential:
High, Low

Research_Contribution:
High, Medium, Low

Risk_Level:
High, Medium

Return this JSON exactly:

{{
"Market_Potential": "",
"Competition_Level": "",
"Technology_Readiness": "",
"Patent_Potential": "",
"Research_Contribution": "",
"Risk_Level": ""
}}
"""

    generator = _get_generator()
    response = generator(
        prompt,
        max_new_tokens=120,
        do_sample=False,
        temperature=0.2,
        return_full_text=False
    )

    raw_output = response[0].get("generated_text", "").strip()
    return _extract_json(raw_output)
