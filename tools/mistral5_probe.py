"""Measure queued client latency, answer accuracy and GPU energy on a local OpenAI-compatible server.

Run beside the server on an otherwise idle GPU. Clients are offered load, not active decode slots.
A depth is a requested number of filler words. The server reports the actual token count.
"""
import argparse
import concurrent.futures
import json
import random
import statistics
import subprocess
import threading
import time
import urllib.request


def prompt(seed, words):
    rng = random.Random(seed)
    answer = str(rng.randrange(100000, 1000000))
    filler = rng.choices(" sea hill snow wind rain cloud leaf lake sun sky".split(), k=words)
    filler.insert(words // 3, f"\nThe requested code is {answer}.\n")
    return " ".join(filler) + "\nReply with only the requested six-digit code.", answer


def request(base, model, seed, words, limit):
    content, answer = prompt(seed, words)
    body = dict(model=model, messages=[dict(role="user", content=content)], temperature=0,
                max_tokens=limit, reasoning_effort="low", stream=True, stream_options={"include_usage": True})
    req = urllib.request.Request(base + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    start = time.perf_counter()
    first = visible = usage = finish = None
    reply = ""
    with urllib.request.urlopen(req, timeout=3600) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if event.get("error"):
                raise RuntimeError(event["error"])
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                text = delta.get("content") or ""
                if text or delta.get("reasoning") or delta.get("reasoning_content"):
                    first = first or time.perf_counter()
                if text:
                    visible = visible or time.perf_counter()
                    reply += text
                finish = choice.get("finish_reason") or finish
    if not usage or not first or not finish:
        raise RuntimeError("stream missing token, finish reason or usage")
    return dict(seed=seed, correct=reply.strip() == answer and finish == "stop", finish=finish,
                ttft_s=first-start, visible_s=visible-start if visible else None,
                elapsed_s=time.perf_counter()-start, prompt=usage["prompt_tokens"],
                generated=usage["completion_tokens"], cached=(usage.get("prompt_tokens_details") or {}).get("cached_tokens"))


def sample(stop, readings):
    with subprocess.Popen(["nvidia-smi", "-i", "0", "--query-gpu=power.draw,temperature.gpu,fan.speed,memory.used",
                           "--format=csv,noheader,nounits", "-lms", "250"], stdout=subprocess.PIPE, text=True) as proc:
        try:
            for line in proc.stdout:
                if stop.is_set():
                    break
                values = [float(v) if v.strip().replace(".", "", 1).isdigit() else None for v in line.split(",")]
                if len(values) == 4:
                    readings.append((time.perf_counter(), *values))
        finally:
            proc.terminate()


def measure(args, words, clients):
    readings, stop = [], threading.Event()
    sampler = threading.Thread(target=sample, args=(stop, readings), daemon=True)
    sampler.start()
    start = time.perf_counter()
    try:
        with concurrent.futures.ThreadPoolExecutor(clients) as pool:
            jobs = [pool.submit(request, args.base, args.model, args.seed+i, words, args.limit) for i in range(clients)]
            rows = [job.result() for job in jobs]
    finally:
        elapsed = time.perf_counter()-start
        stop.set()
        sampler.join(2)
    tokens = sum(r["generated"] for r in rows)
    watts = [r[1] for r in readings if r[1] is not None]
    energy = statistics.mean(watts)*elapsed if len(watts) >= 4 else None
    return dict(model=args.model, label=args.label, words=words, clients=clients, seconds=elapsed,
                correct=sum(r["correct"] for r in rows), aggregate_tps=tokens/elapsed,
                gpu_tokens_per_joule=tokens/energy if energy else None, samples=len(watts),
                peak_temp_c=max((r[2] for r in readings if r[2] is not None), default=None),
                peak_fan_pct=max((r[3] for r in readings if r[3] is not None), default=None),
                peak_mib=max((r[4] for r in readings if r[4] is not None), default=None), requests=rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", default="http://127.0.0.1:8097/v1")
    p.add_argument("--model", required=True)
    p.add_argument("--label", required=True, help="engine revision and runtime settings")
    p.add_argument("--words", nargs="+", type=int, default=[0])
    p.add_argument("--clients", nargs="+", type=int, choices=range(1, 9), default=[1])
    p.add_argument("--seed", type=int, default=73)
    p.add_argument("--limit", type=int, default=256)
    args = p.parse_args()
    for depth in args.words:
        for count in args.clients:
            result = measure(args, depth, count)
            print(json.dumps(result), flush=True)
            if result["correct"] != count:
                raise SystemExit("retrieval check failed")
