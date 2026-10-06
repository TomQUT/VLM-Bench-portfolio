import json


def parse_json_answer(response):
    text = response.split("</think>")[-1].strip()
    if text.startswith("```"):
        text = text.strip("`").split("\n", 1)[-1]
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1:
        return None
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
