import importlib
import json
import math
import os
import random
import re
from copy import deepcopy
from http.client import HTTPConnection

from .data import dump, require, write_line
from .tasks import run_task, validate_inputs

HINTS = {
    "integer": "End with the integer answer on its own line.",
    "choice": "End with the single option letter on its own line.",
    "grid": "Return the exact solution grid as JSON.",
    "exact": "End with the final answer on its own line.",
}


def clean_answer(text):
    matches = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if matches:
        return matches[-1].strip()
    return re.sub(
        r"^(?:final\s+)?answer\s*[:=]\s*",
        "",
        text.strip().splitlines()[-1],
        flags=re.IGNORECASE,
    ).strip()


def grid(text):
    if isinstance(text, str):
        text = re.sub(
            r"^" + chr(96) * 3 + r"(?:json)?\s*|\s*" + chr(96) * 3 + r"$",
            "",
            text.strip(),
            flags=re.IGNORECASE,
        )
        text = json.loads(text)
    require(isinstance(text, (list, dict)) and text, "Need a nonempty grid")
    return json.dumps(text, sort_keys=True, allow_nan=False, ensure_ascii=False)


def grade(answer, response, kind):
    if kind == "grid":
        expected = grid(answer)
        try:
            return int(grid(response) == expected)
        except (ValueError, TypeError):
            return 0
    require(
        isinstance(answer, (int, str)) and type(answer) != bool and str(answer).strip(),
        "Missing answer",
    )
    y = str(answer).strip()
    if kind == "integer":
        require(re.fullmatch(r"\d{1,3}", y), "Reference outside 0 to 999")
    elif kind == "choice":
        require(re.fullmatch("[A-Ja-j]", y), "Use option letters")
    elif kind != "exact":
        raise ValueError("Need a task adapter")
    if not response.strip():
        return 0
    value = clean_answer(response)
    if kind == "choice":
        return int(value.upper() == y.upper())
    if kind == "integer":
        return int(bool(re.fullmatch(r"\d{1,3}", value)) and int(y) == int(value))
    return int(value == y)


def chat(model, prompt, seed, settings, port):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": settings["temperature"],
        "top_p": settings["top_p"],
        "max_tokens": settings["max_tokens"],
        "seed": seed,
    }
    headers = {"Content-Type": "application/json"}
    if os.environ.get("ADAMEM_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["ADAMEM_API_KEY"]
    conn = HTTPConnection("127.0.0.1", port, timeout=900)
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=dump(payload).encode("utf-8"),
            headers=headers,
        )
        reply = conn.getresponse()
        require(reply.status == 200, f"Generation failed with HTTP {reply.status}")
        data = json.loads(reply.read())
    finally:
        conn.close()
    text = data["choices"][0]["message"]["content"]
    require(isinstance(text, str), "Expected generated text")
    return text


class Agent:
    def __init__(self, opt, config, data, stream):
        self.cfg = config
        self.profile = config["benchmarks"][opt.dataset]
        self.data = data
        self.dataset = opt.dataset
        self.model = opt.model
        self.stream = stream
        self.port = opt.port
        self.rng = random.Random(opt.seed)
        self.adapter = None
        if opt.adapter:
            module, name = opt.adapter.split(":", 1)
            self.adapter = getattr(importlib.import_module(module), name)
            require(callable(self.adapter), "Invalid task adapter")
        else:
            for row in data.values():
                if row["split"] == "bank":
                    continue
                if self.profile["grader"] not in HINTS:
                    validate_inputs(self.profile["grader"], row)
                    continue
                kind = (
                    self.profile["grader"]
                    if row["split"] == "test"
                    else row.get("grader", "exact")
                )
                grade(row["answer"], "", kind)

    def __call__(self, phase, q, memories, draw):
        row = self.data[q]
        require(row["split"] == phase, "Query split mismatch")
        require(
            len(memories) == len(set(memories))
            and all(self.data[i]["split"] == "bank" for i in memories),
            "Invalid ordered memories",
        )
        examples = [
            {k: self.data[i][k] for k in ("sample_id", "task", "response")}
            for i in memories
        ]
        seed = self.rng.randrange(2**31)
        settings = deepcopy(self.cfg["agent"])
        if self.dataset == "ALFWorld":
            settings["max_tokens"] = settings["episode_max_tokens"]
        if self.adapter:
            result = self.adapter(
                stage=phase,
                dataset=self.dataset,
                record=deepcopy(row),
                memories=examples,
                draw=draw,
                model=self.model,
                seed=seed,
                generation=settings,
            )
            require(
                isinstance(result, dict)
                and "verdict" in result
                and (
                    result.get("response") is not None or bool(result.get("evidence"))
                ),
                "Need a verdict and response or environment evidence",
            )
        elif self.profile["grader"] not in HINTS:
            result = run_task(
                self.profile["grader"],
                phase,
                row,
                examples,
                seed,
                settings,
                lambda prompt, current: chat(
                    self.model, prompt, current, settings, self.port
                ),
            )
        else:
            kind = (
                self.profile["grader"]
                if phase == "test"
                else row.get("grader", "exact")
            )
            prompt = "\n\n".join(
                [x["task"] + "\n" + x["response"] for x in examples]
                + [row["task"] + "\n" + HINTS[kind]]
            )
            text = chat(self.model, prompt, seed, settings, self.port)
            result = {"response": text, "verdict": grade(row["answer"], text, kind)}
        value = result["verdict"]
        if phase == "test" and self.profile["metric"] == "SARI":
            require(
                type(value) in (int, float)
                and math.isfinite(value)
                and 0 <= value <= 100,
                "Expected item SARI in [0,100]",
            )
        else:
            require(
                type(value) in (bool, int) and value in (0, 1),
                "Binary feedback required",
            )
            value = int(value)
        write_line(
            self.stream,
            {
                "stage": phase,
                "sample_id": q,
                "ordered_bank_ids": memories,
                "draw": draw,
                "seed": seed,
                "result": result,
            },
        )
        return value
