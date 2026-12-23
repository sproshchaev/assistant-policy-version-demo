import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from urllib.request import Request, urlopen

from policy import MODES, REGISTRY, REQUIRED, make_messages, normalize_case, read_data, read_rules


OPTIONS = {"temperature": 0, "seed": 184, "max_tokens": 192, "stream": False}
SCHEMA_MODE = "filtered_schema"
CAPTURE_MODES = (*MODES, SCHEMA_MODE)
STATES = ("answer", "clarify", "escalate")
OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "state": {"enum": list(STATES)},
        "rules": {"type": "array", "items": {"type": "string"}},
        "decision": {"anyOf": [{"enum": REGISTRY["decisions"]}, {"type": "null"}]},
        "missing": {"type": "array", "items": {"enum": list(REQUIRED)}},
    },
    "required": ["state", "rules", "decision", "missing"],
    "additionalProperties": False,
}


def make_payload(mode, rules, case):
    message_mode = "filtered" if mode == SCHEMA_MODE else mode
    payload = {**OPTIONS, "messages": make_messages(message_mode, rules, case)}
    if mode == SCHEMA_MODE:
        payload["response_format"] = {"type": "json_schema", "schema": OUTPUT_SCHEMA}
    return payload


def capture(args, rules, case, mode):
    target = args.work / f'{case["id"]}-{mode}.json'
    payload = make_payload(mode, rules, case)
    request = Request(
        f"http://127.0.0.1:{args.port}/v1/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=600) as response:
        choice = json.load(response)["choices"][0]

    record = {
        "case": case["id"], "mode": mode, "registry_version": REGISTRY["version"],
        "finish_reason": choice["finish_reason"],
        "content": choice["message"]["content"],
    }
    target.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")
    print(record["case"], mode, record["finish_reason"], file=sys.stderr, flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description="Record a paired experiment on a local llama.cpp server.")
    parser.add_argument("work", type=Path, help="New directory for per-case results from this run.")
    parser.add_argument("--port", type=int, default=11884)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--with-schema", action="store_true")
    args = parser.parse_args()
    try:
        args.work.mkdir(parents=True)
    except FileExistsError:
        parser.error(f"choose a new capture directory: {args.work}")
    rules = read_rules()
    cases = [normalize_case(case) for case in read_data("cases.json")]
    modes = CAPTURE_MODES if args.with_schema else MODES
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(capture, args, rules, case, mode) for case in cases for mode in modes]
        records = [job.result() for job in jobs]
    for record in records:
        print(json.dumps(record, ensure_ascii=False))


if __name__ == "__main__":
    main()
