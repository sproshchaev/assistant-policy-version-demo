import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
from urllib.request import Request, urlopen

from policy import MODES, make_messages, read_data


OPTIONS = {"temperature": 0, "seed": 184, "max_tokens": 192, "stream": False}


def capture(args, rules, case, mode):
    target = args.work / f'{case["id"]}-{mode}.json'
    payload = {**OPTIONS, "messages": make_messages(mode, rules, case)}
    request = Request(
        f"http://127.0.0.1:{args.port}/v1/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=600) as response:
        choice = json.load(response)["choices"][0]

    record = {
        "case": case["id"], "mode": mode, "finish_reason": choice["finish_reason"],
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
    args = parser.parse_args()
    try:
        args.work.mkdir(parents=True)
    except FileExistsError:
        parser.error(f"choose a new capture directory: {args.work}")
    rules = read_data("rules.json")
    cases = read_data("cases.json")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(capture, args, rules, case, mode) for case in cases for mode in MODES]
        records = [job.result() for job in jobs]
    for record in records:
        print(json.dumps(record, ensure_ascii=False))


if __name__ == "__main__":
    main()
