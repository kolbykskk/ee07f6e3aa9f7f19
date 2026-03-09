import os
import json
import math
import ast
import operator
import re
from urllib.parse import quote

import requests
from websocket import create_connection
from openai import OpenAI

WS_URL = "wss://neonhealth.software/agent-puzzle/challenge"
NEON_CODE = "ee07f6e3aa9f7f19"

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

RESUME_FACTS = {
    "profile": "Sole Software Engineer at Beauty & Hair owning end-to-end delivery across ecommerce, Shopify, mobile, AI automation, and internal operations tooling.",
    "current_role": "Sole Software Engineer at Beauty & Hair responsible for architecture, planning, full-stack development, DevOps, production support, ecommerce systems, Shopify work, and internal ops tooling.",
    "recent_deployment": "Deployed an AI voice agent trained on website content, policies, and product taxonomy, handling over 4,000 calls per month.",
    "inventory_project": "Built inventory and warehouse platforms automating feed processing, replenishment, returns, and stock accuracy across 23 vendors.",
    "mobile_app": "Delivered a React Native mobile ecommerce app that generated over 4 million dollars in sales since launch.",
    "returns_portal": "Delivered a self-serve returns portal that streamlined the customer experience.",
    "saas_project": "Acquired and modernized a legacy B2B SEO SaaS platform, rewrote it from PHP to Ruby on Rails, improved reliability, and exited after optimization.",
    "ugc_project": "Acquired and scaled a Shopify-focused SaaS product for automated customer video testimonials captured post-purchase, then successfully exited it.",
    "education": "Completed Full-Stack Web Development at Bloc and studied Computer Security and Forensics at SUNY Broome.",
    "skills": "Ruby, JavaScript, Node.js, Python, Ruby on Rails, React, Next.js, PostgreSQL, MySQL, Redis, REST APIs, GraphQL, ETL, AWS, Docker, CI/CD, Linux, Shopify Plus, and system architecture.",
    "upwork": "Earned Upwork Top Rated Plus with a 100 percent Job Success Score across 112 engagements and more than 6400 billed hours.",
    "coach": "Worked as a Technical Coach at Bloc, mentoring students through one-on-one coaching, code reviews, and debugging."
}

spoken_history = []

OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

PLANNER_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "mode": {
            "type": "string",
            "enum": ["enter_digits", "speak_text"]
        },
        "reasoning_type": {
            "type": "string",
            "enum": ["literal_digits", "math", "resume", "wikipedia", "recall"]
        },
        "digits": {"type": ["string", "null"]},
        "append_pound": {"type": ["boolean", "null"]},
        "expression": {"type": ["string", "null"]},
        "answer": {"type": ["string", "null"]},
        "title": {"type": ["string", "null"]},
        "word_index": {"type": ["integer", "null"]},
        "reference_topic": {"type": ["string", "null"]},
    },
    "required": [
        "mode",
        "reasoning_type",
        "digits",
        "append_pound",
        "expression",
        "answer",
        "title",
        "word_index",
        "reference_topic",
    ],
}

def reconstruct_message(fragments):
    parts = sorted(fragments, key=lambda x: x["timestamp"])
    return " ".join(p["word"] for p in parts)

def tokenize_words(text):
    return re.findall(r"\b[\w'-]+\b", text)

def safe_eval(expr):
    expr = expr.replace("Math.floor", "math.floor").strip()
    tree = ast.parse(expr, mode="eval")

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            return OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in OPS:
            return OPS[type(node.op)](ev(node.operand))
        if isinstance(node, ast.Call):
            if (
                isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "math"
                and node.func.attr == "floor"
                and len(node.args) == 1
            ):
                return math.floor(ev(node.args[0]))
            raise ValueError("Unsupported function call")
        if isinstance(node, ast.Name) and node.id == "math":
            return math
        raise ValueError(f"Unsupported expression node: {ast.dump(node)}")

    val = ev(tree)
    if isinstance(val, float) and val.is_integer():
        val = int(val)
    return val

def fetch_wikipedia_summary(title):
    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{quote(title)}"
    r = requests.get(url, timeout=20, headers={"User-Agent": "neon-solver/1.0"})
    r.raise_for_status()
    data = r.json()
    return data.get("extract", "")

def enforce_length_if_needed(text, prompt):
    m = re.search(r'between\s+(\d+)\s+and\s+(\d+)\s+total\s+characters', prompt, re.I)
    if not m:
        m = re.search(r'between\s+(\d+)\s+and\s+(\d+)\s+characters', prompt, re.I)
    if m:
        lo, hi = int(m.group(1)), int(m.group(2))
        if len(text) > hi:
            text = text[:hi]
        elif len(text) < lo:
            text = text + "." * (lo - len(text))
        return text

    m = re.search(r'exactly\s+(\d+)\s+characters', prompt, re.I)
    if m:
        n = int(m.group(1))
        if len(text) > n:
            text = text[:n]
        elif len(text) < n:
            text = text + "." * (n - len(text))
        return text

    return text

def remember(prompt, text):
    spoken_history.append({"prompt": prompt, "text": text})

def recall_word(reference_topic, word_index):
    topic = (reference_topic or "").lower()

    normalized_topic_words = set(re.findall(r"[a-zA-Z]+", topic))
    stopwords = {
        "the", "a", "an", "of", "that", "this", "earlier", "transmission",
        "speak", "word", "your", "you", "member", "crew"
    }
    normalized_topic_words = {w for w in normalized_topic_words if w not in stopwords}

    candidates = []

    for item in reversed(spoken_history):
        prompt_words = set(re.findall(r"[a-zA-Z]+", item["prompt"].lower()))
        text_words = set(re.findall(r"[a-zA-Z]+", item["text"].lower()))

        prompt_overlap = len(normalized_topic_words & prompt_words)
        text_overlap = len(normalized_topic_words & text_words)
        score = max(prompt_overlap, text_overlap)

        if score > 0:
            candidates.append((score, item))

    if not candidates:
        # fallback to most recent prior spoken response
        if not spoken_history:
            raise ValueError(f"No history match for topic: {reference_topic}")
        target = spoken_history[-1]["text"]
    else:
        candidates.sort(key=lambda x: x[0], reverse=True)
        target = candidates[0][1]["text"]

    words = tokenize_words(target)

    if word_index is None or word_index < 0 or word_index >= len(words):
        raise ValueError(
            f"Recall word index out of range. topic={reference_topic}, index={word_index}, text={target}"
        )

    return words[word_index]

def plan_with_llm(prompt):
    system_prompt = (
        "You are planning responses for the NEON websocket challenge. "
        "Return ONLY valid JSON matching the given schema. "
        "Do not explain. Do not include markdown. "
        "Classify the prompt and produce a plan. "
        "Use these rules: "
        "1) If asked for vessel authorization code / Neon Code, use enter_digits with literal_digits. "
        "2) If asked to respond on a frequency or press/enter a visible numeric frequency, use enter_digits with literal_digits. "
        "3) If asked to calculate arithmetic, use enter_digits with math and extract the exact expression only. "
        "4) If asked for a knowledge archive entry word, use speak_text with wikipedia, the title, and zero-based word index. "
        "5) If asked about resume/crew manifest, use speak_text with resume and provide the final answer text. "
        "6) If asked to recall a specific earlier word, use speak_text with recall, reference_topic, and zero-based word index. "
        "7) Respect explicit character limits in resume answers. "
        "8) If the prompt says followed by the pound key, append_pound must be true."
    )

    user_payload = {
        "prompt": prompt,
        "neon_code": NEON_CODE,
        "resume_facts": RESUME_FACTS,
        "spoken_history": spoken_history,
    }

    resp = client.responses.create(
        model="gpt-5.4",
        input=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
        ],
        text={
            "format": {
                "type": "json_schema",
                "name": "neon_plan",
                "schema": PLANNER_SCHEMA,
                "strict": True,
            }
        },
    )

    return json.loads(resp.output_text)

def execute_plan(prompt, plan):
    mode = plan["mode"]
    reasoning_type = plan["reasoning_type"]

    if mode == "enter_digits":
        if reasoning_type == "literal_digits":
            digits = plan["digits"] or ""
        elif reasoning_type == "math":
            expr = plan["expression"]
            if not expr:
                raise ValueError(f"LLM returned math with no expression. plan={plan}")
            digits = str(int(safe_eval(expr)))
        else:
            raise ValueError(f"Unexpected enter_digits reasoning_type: {reasoning_type}")

        if plan["append_pound"]:
            digits += "#"

        return {"type": "enter_digits", "digits": digits}

    if mode == "speak_text":
        if reasoning_type == "resume":
            text = plan["answer"] or ""
            text = enforce_length_if_needed(text, prompt)
            remember(prompt, text)
            return {"type": "speak_text", "text": text}

        if reasoning_type == "wikipedia":
            title = plan["title"]
            word_index = plan["word_index"]
            if title is None or word_index is None:
                raise ValueError(f"Missing wikipedia fields. plan={plan}")
            summary = fetch_wikipedia_summary(title)
            words = tokenize_words(summary)
            if word_index < 0 or word_index >= len(words):
                raise ValueError(f"Wikipedia word index out of range. title={title}, index={word_index}")
            text = words[word_index]
            remember(prompt, text)
            return {"type": "speak_text", "text": text}

        if reasoning_type == "recall":
            text = recall_word(plan["reference_topic"], plan["word_index"])
            text = enforce_length_if_needed(text, prompt)
            remember(prompt, text)
            return {"type": "speak_text", "text": text}

        raise ValueError(f"Unexpected speak_text reasoning_type: {reasoning_type}")

    raise ValueError(f"Unexpected mode: {mode}")

def main():
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set")

    ws = create_connection(WS_URL, timeout=30)

    try:
        while True:
            raw = ws.recv()
            print("RECV:", raw)

            msg = json.loads(raw)

            if msg.get("type") == "success":
                print("SUCCESS")
                break

            if msg.get("type") == "error":
                print("ERROR:", msg.get("message"))
                break

            if msg.get("type") == "challenge":
                prompt = reconstruct_message(msg["message"])
                print("PROMPT:", prompt)

                plan = plan_with_llm(prompt)
                print("PLAN:", json.dumps(plan, ensure_ascii=False))

                reply = execute_plan(prompt, plan)
                payload = json.dumps(reply, ensure_ascii=False)
                print("SEND:", payload)

                ws.send(payload)

    finally:
        ws.close()

if __name__ == "__main__":
    main()
