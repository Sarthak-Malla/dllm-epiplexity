"""Score saved MATH500 completions with explicit final-answer extraction.

In the dllm environment, run this file with the absolute paths to the
lm-eval samples_hendrycks_math500_*.jsonl files as positional arguments.
Pass --show-changes to inspect the individual score changes.
Pass --math-verify with Math-Verify 0.9.0 available for a symbolic cross-check.
"""

import argparse
import json
import re
from functools import lru_cache
from pathlib import Path

from lm_eval.tasks.hendrycks_math import utils as math_utils


FINAL_ANSWER = re.compile(
    r"(?:\bfinal[ \t]+answer\b(?:[ \t]+is\b)?|\bthe[ \t]+answer[ \t]+is\b"
    r"|^[ \t#*]*answer(?=[ \t*]*[:：]))[ \t*]*[:：]?[ \t*]*",
    re.IGNORECASE | re.MULTILINE,
)
MATH_DELIMITERS = re.compile(
    r"(?:\$\$(.+?)\$\$|\$([^$]+)\$|\\\[(.+?)\\\]|\\\((.+?)\\\))"
    r"(?=[ \t]*(?:[.!。](?:\s|$)|\n|$))",
    re.DOTALL,
)


def clean_answer(answer: str) -> str:
    answer = answer.strip().rstrip(".。 ")
    delimited = MATH_DELIMITERS.fullmatch(answer)
    if delimited:
        answer = next(group for group in delimited.groups() if group is not None)
    else:
        # Some short completions contain only one side of a dollar delimiter.
        answer = re.sub(r"^\$(?!\$)|(?<![\\$])\$$", "", answer)
    text = re.fullmatch(r"\\text\{([^{}]+)\}", answer.strip())
    return (text[1] if text else answer).strip()


def extract_answer(response: str) -> str:
    response = re.sub(r"<br\s*/?>", "\n", response, flags=re.IGNORECASE)
    response = response.rstrip("\u200b \t\r\n")
    # A recurring generation suffix in the saved outputs follows answers and prose.
    response = re.sub(r"(?:\s+Iterate)+$", "", response)
    markers = list(FINAL_ANSWER.finditer(response))
    answer_region = response[markers[-1].end() :] if markers else response

    boxed = math_utils.last_boxed_only_string(answer_region)
    if boxed:
        braced = re.fullmatch(r"\\(?:boxed|fbox)\s*\{(.*)\}", boxed, re.DOTALL)
        if braced:
            return clean_answer(braced[1])
        if boxed.startswith(r"\boxed "):
            return clean_answer(boxed.removeprefix(r"\boxed "))

    if markers:
        delimited = MATH_DELIMITERS.match(answer_region.lstrip())
        if delimited:
            answer = next(group for group in delimited.groups() if group is not None)
            return clean_answer(answer)
        lines = answer_region.strip().splitlines()
        if lines:
            return clean_answer(lines[0])

    return clean_answer(response)


def filter_answers(resps: list[list[str]], docs: list[dict]) -> list[str]:
    return [extract_answer(resp[0]) for resp in resps]


def process_results(doc: dict, results: list[str]) -> dict[str, int]:
    boxed_target = math_utils.last_boxed_only_string(doc["solution"])
    target = math_utils.remove_boxed(boxed_target)
    return {"exact_match": int(math_utils.is_equiv(results[0], clean_answer(target)))}


@lru_cache(maxsize=500)
def parse_gold(target: str) -> list:
    from math_verify import parse

    return parse(r"\boxed{" + target + "}", parsing_timeout=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path, nargs="+")
    parser.add_argument("--show-changes", action="store_true")
    parser.add_argument("--math-verify", action="store_true")
    args = parser.parse_args()
    if args.math_verify:
        from math_verify import parse, verify

    for path in args.samples:
        with path.open(encoding="utf-8") as samples:
            rows = [json.loads(line) for line in samples]
        original_correct = 0
        gained, lost = 0, 0
        math_verify_correct = 0
        unparsed_gold = 0
        for row in rows:
            original = row["exact_match"]
            recorded = math_utils.process_results(row["doc"], row["filtered_resps"])
            if recorded["exact_match"] != original:
                raise ValueError(f"Original score mismatch in {path}, document {row['doc_id']}")
            original_correct += original
            answer = filter_answers(row["resps"], [row["doc"]])[0]
            corrected = process_results(row["doc"], [answer])["exact_match"]
            gained += corrected > original
            lost += corrected < original
            response = row["resps"][0][0]
            verification = {}
            if args.math_verify:
                gold = parse_gold(row["target"])
                parsed = parse(response, parsing_timeout=1)
                symbolic = int(verify(gold, parsed, timeout_seconds=1))
                math_verify_correct += symbolic
                unparsed_gold += not gold
                verification = {"math_verify": symbolic, "parsed": list(map(str, parsed))}
            if args.show_changes and (corrected != original or verification.get("math_verify", original) != original):
                change = {
                    "run": path.parent.name,
                    "doc_id": row["doc_id"],
                    "target": row["target"],
                    "original": original,
                    "corrected": corrected,
                    "extracted": answer,
                    "response_tail": response[-180:],
                    **verification,
                }
                print(json.dumps(change, ensure_ascii=False))
        summary = {
            "run": path.parent.name,
            "samples": len(rows),
            "original_correct": original_correct,
            "gained": gained,
            "lost": lost,
            "corrected_correct": original_correct + gained - lost,
        }
        if args.math_verify:
            summary.update(math_verify_correct=math_verify_correct, unparsed_gold=unparsed_gold)
        print(json.dumps(summary))


if __name__ == "__main__":
    main()
