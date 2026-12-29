import json
import os
import random
import re
from http.client import HTTPConnection
from pathlib import Path

from .data import dump, require, token


def validate_inputs(kind, row):
    if kind == "environment":
        path = Path(row["game"])
        require(
            path.suffix == ".tw-pddl" and path.is_file(),
            "Provide the local ALFWorld game",
        )
    elif kind == "sandbox":
        require(
            os.getenv("ADAMEM_JUDGE_PORT") is not None,
            "Set ADAMEM_JUDGE_PORT or supply a trusted grading adapter",
        )
        require(0 < int(os.environ["ADAMEM_JUDGE_PORT"]) < 65536, "Invalid judge port")
        require(token(row.get("judge_id")), "Specify the evaluation harness problem ID")
    elif kind == "qdmr":
        require(
            isinstance(row.get("answer"), str) and row["answer"].strip(),
            "Empty QDMR reference",
        )
        require(
            isinstance(row.get("source"), str) and row["source"].strip(),
            "Missing source question",
        )
    else:
        raise ValueError("Unknown grader")


def sari_single(source, prediction, reference):
    require(source.strip() and reference.strip(), "Need source and reference")

    def tokens(text, n):
        words = text.lower().split()
        return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}

    def f_measure(pred, gold):
        return 2 * len(pred & gold) / (len(pred) + len(gold)) if pred or gold else 1.0

    total = 0.0
    for n in range(1, 5):
        inp, out, target = [tokens(s, n) for s in (source, prediction, reference)]
        removed = inp - out
        precision = len(removed - target) / len(removed) if removed else 1.0
        total += (
            f_measure(out & inp, target & inp)
            + f_measure(out - inp, target - inp)
            + precision
        )
    return total * 100 / 12


def run_game(row, prompt, seed, settings, generate):
    import textworld
    from alfworld.agents.environment.alfred_tw_env import AlfredDemangler

    env = textworld.start(
        str(row["game"]),
        textworld.EnvInfos(won=True, admissible_commands=True),
        wrappers=[AlfredDemangler],
    )
    trace = []
    rng = random.Random(seed)
    try:
        state = env.reset()
        for _ in range(settings["episode_max_rounds"]):
            if state["won"]:
                break
            observation = state["feedback"]
            commands = state["admissible_commands"]
            prompt += (
                "\n"
                + observation
                + "\nChoose one action from "
                + json.dumps(commands)
                + ". Return only the command."
            )
            used_seed = rng.randrange(2**31)
            answer = generate(prompt, used_seed)
            action = (
                answer.strip().splitlines()[-1].strip().lstrip("> ").strip()
                if answer.strip()
                else ""
            )
            state, _, done = env.step(action)
            trace.append(
                {
                    "observation": observation,
                    "commands": commands,
                    "seed": used_seed,
                    "response": answer,
                    "action": action,
                    "won": bool(state["won"]),
                }
            )
            prompt += "\n> " + action
            if done:
                break
        return {
            "evidence": {"trace": trace, "last_observation": state["feedback"]},
            "verdict": int(state["won"]),
        }
    finally:
        env.close()


def ask_judge(problem, code, stage):
    conn = HTTPConnection(
        "127.0.0.1", int(os.environ["ADAMEM_JUDGE_PORT"]), timeout=900
    )
    payload = {
        "problem_id": problem,
        "language": "python",
        "program": code,
        "stage": stage,
    }
    try:
        conn.request(
            "POST",
            "/judge",
            body=dump(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        reply = conn.getresponse()
        require(reply.status == 200, f"Judge returned HTTP {reply.status}")
        result = json.loads(reply.read())
    finally:
        conn.close()
    require(
        result.get("problem_id") == problem and result.get("complete") is True,
        "Judge coverage mismatch",
    )
    passed, total = result["passed"], result["total"]
    require(
        type(passed) is int
        and type(total) is int
        and total > 0
        and 0 <= passed <= total,
        "Invalid test counts",
    )
    return result


def run_task(kind, phase, row, examples, seed, settings, generate):
    prompt = "\n\n".join(
        [x["task"] + "\n" + x["response"] for x in examples] + [row["task"]]
    )
    if kind == "environment":
        return run_game(row, prompt, seed, settings, generate)
    if kind == "qdmr":
        text = generate(prompt + "\nOutput the question decomposition only.", seed)
        score = (
            sari_single(row["source"], text, row["answer"])
            if phase == "test"
            else int(text.strip() == row["answer"].strip())
        )
        return {"response": text, "verdict": score}
    require(kind == "sandbox", "Unexpected graded task")
    text = generate(prompt + "\nReturn only the Python solution.", seed)
    ticks = chr(96) * 3
    blocks = re.findall(
        ticks + r"(?:python3?|py)?\s*\n(.*?)" + ticks,
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    code = (blocks[-1] if blocks else text).strip()
    result = ask_judge(row["judge_id"], code, phase)
    return {
        "response": text,
        "program": code,
        "evidence": result,
        "verdict": int(result["passed"] == result["total"]),
    }
