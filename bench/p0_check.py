#!/usr/bin/env python3
"""P0 correctness gate for a vLLM OpenAI-compatible server.

- Fixed prompt set, greedy decoding (temperature=0).
- Collects generated token IDs, text, token logprobs and top-5 alternatives.
- Modes:
    collect   : run fixed prompts sequentially + repeated + concurrent
    compare   : compare a candidate JSON against a reference JSON (e.g. FP8 vs BF16)

Usage:
  python3 bench/p0_check.py collect --url http://127.0.0.1:58000 --model v4-flash-base --out p0_fp8.json
  python3 bench/p0_check.py compare --candidate p0_fp8.json --reference p0_bf16.json --out p0_compare.json
"""
import argparse
import concurrent.futures
import json
import math
import sys
import time
import urllib.request

PROMPTS = [
    ("zh_explain_gd", "用一句话解释什么是梯度下降。"),
    ("en_math", "What is 17 * 23? Answer with just the number."),
    ("code_square", "Write a Python function that returns the square of an integer."),
    ("zh_weekday", "如果今天是星期三，再过 10 天是星期几？"),
    ("en_dehydration", "List three symptoms of dehydration."),
]


def post_json(url, payload, timeout=120):
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def tokenize(base_url, model, text):
    r = post_json(base_url + "/tokenize", {"model": model, "prompt": text})
    return r["tokens"]


def detokenize(base_url, model, ids):
    r = post_json(base_url + "/detokenize", {"model": model, "tokens": ids})
    return r.get("text", "")


def generate(base_url, model, token_ids, max_tokens=8, logprobs=5):
    payload = {
        "model": model,
        "prompt": token_ids,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 0,
        "logprobs": logprobs,
        "return_token_ids": True,
    }
    t0 = time.time()
    r = post_json(base_url + "/v1/completions", payload, timeout=300)
    wall = time.time() - t0
    ch = r["choices"][0]
    lp = ch.get("logprobs") or {}
    return {
        "text": ch.get("text", ""),
        "token_ids": ch.get("token_ids") or [],
        "finish_reason": ch.get("finish_reason"),
        "wall_s": wall,
        "logprobs": {
            "tokens": lp.get("tokens", []),
            "token_logprobs": lp.get("token_logprobs", []),
            "top_logprobs": lp.get("top_logprobs", []),
        },
    }


def collect(args):
    base = args.url.rstrip("/")
    out = {
        "meta": {
            "url": base,
            "model": args.model,
            "max_tokens": args.max_tokens,
            "logprobs": args.logprobs,
            "temperature": 0.0,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        },
        "prompts": [],
        "sequential": {},
        "repeat": {},
        "prefix_cache_hit": {},
        "concurrent_batch": {},
        "concurrent_identical": {},
    }
    for name, text in PROMPTS:
        ids = tokenize(base, args.model, text)
        out["prompts"].append({"name": name, "text": text, "token_ids": ids})

    # 1) sequential c=1
    for p in out["prompts"]:
        out["sequential"][p["name"]] = generate(
            base, args.model, p["token_ids"], args.max_tokens, args.logprobs
        )
        print("[seq]", p["name"], out["sequential"][p["name"]]["token_ids"], flush=True)

    # 2) repeated identical request (prefix cache hit / determinism)
    p0 = out["prompts"][0]
    out["repeat"][p0["name"]] = generate(
        base, args.model, p0["token_ids"], args.max_tokens, args.logprobs
    )
    # explicit second identical request after other work -> likely prefix cache hit
    for p in out["prompts"][1:]:
        generate(base, args.model, p["token_ids"], args.max_tokens, args.logprobs)
    out["prefix_cache_hit"][p0["name"]] = generate(
        base, args.model, p0["token_ids"], args.max_tokens, args.logprobs
    )

    # 3) concurrent batch of all prompts (c=5)
    def one(p):
        return p["name"], generate(
            base, args.model, p["token_ids"], args.max_tokens, args.logprobs
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
        for name, res in ex.map(one, out["prompts"]):
            out["concurrent_batch"][name] = res
    print("[concurrent_batch] done", flush=True)

    # 4) identical prompt concurrently x4
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(generate, base, args.model, p0["token_ids"], args.max_tokens, args.logprobs) for _ in range(4)]
        out["concurrent_identical"][p0["name"]] = [f.result() for f in futs]
    print("[concurrent_identical] done", flush=True)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("wrote", args.out)


def flat_lp(res):
    return list(zip(res["token_ids"], res["logprobs"]["token_logprobs"], res["logprobs"]["top_logprobs"]))


def cmp_one(a, b):
    """Compare two generation results."""
    ta, tb = a["token_ids"], b["token_ids"]
    n = min(len(ta), len(tb))
    same_tokens = sum(1 for i in range(n) if ta[i] == tb[i])
    same_len = len(ta) == len(tb)
    lps_a = a["logprobs"]["token_logprobs"]
    lps_b = b["logprobs"]["token_logprobs"]
    diffs = []
    for i in range(min(len(lps_a), len(lps_b))):
        x, y = lps_a[i], lps_b[i]
        if x is None or y is None:
            continue
        if isinstance(x, (int, float)) and isinstance(y, (int, float)):
            diffs.append(abs(x - y))
    top1_match = []
    top_text_match = []
    for i in range(min(len(a["logprobs"]["tokens"]), len(b["logprobs"]["tokens"]))):
        top1_match.append(a["logprobs"]["tokens"][i] == b["logprobs"]["tokens"][i])
        top_text_match.append(a["logprobs"]["tokens"][i] == b["logprobs"]["tokens"][i])
    return {
        "len_a": len(ta),
        "len_b": len(tb),
        "same_len": same_len,
        "token_positions": n,
        "same_token_positions": same_tokens,
        "token_agreement": (same_tokens / n) if n else (1.0 if same_len else 0.0),
        "logprob_max_abs_diff": max(diffs) if diffs else None,
        "logprob_mean_abs_diff": (sum(diffs) / len(diffs)) if diffs else None,
        "top1_token_agreement": (sum(top1_match) / len(top1_match)) if top1_match else None,
    }


def finite_check(res):
    lps = [x for x in res["logprobs"]["token_logprobs"] if isinstance(x, (int, float))]
    bad = [x for x in lps if math.isnan(x) or math.isinf(x)]
    return {"n_logprobs": len(lps), "non_finite": len(bad), "min": min(lps) if lps else None, "max": max(lps) if lps else None}


def compare(args):
    cand = json.load(open(args.candidate, encoding="utf-8"))
    ref = json.load(open(args.reference, encoding="utf-8"))
    report = {"candidate": args.candidate, "reference": args.reference, "pairs": {}, "self_checks_candidate": {}, "self_checks_reference": {}}
    for p in cand["prompts"]:
        n = p["name"]
        report["pairs"][n] = cmp_one(cand["sequential"][n], ref["sequential"][n])
    for label, data in [("candidate", cand), ("reference", ref)]:
        sc = {}
        for p in data["prompts"]:
            n = p["name"]
            sc[n] = {
                "finite": finite_check(data["sequential"][n]),
                "repeat_vs_seq": cmp_one(data["sequential"][n], data["repeat"][n]) if n in data.get("repeat", {}) else None,
                "prefix_cache_vs_seq": cmp_one(data["sequential"][n], data["prefix_cache_hit"][n]) if n in data.get("prefix_cache_hit", {}) else None,
                "concurrent_vs_seq": cmp_one(data["sequential"][n], data["concurrent_batch"][n]) if n in data.get("concurrent_batch", {}) else None,
            }
        report["self_checks_" + label] = sc
    # identical concurrent runs
    for label, data in [("candidate", cand), ("reference", ref)]:
        for p in data["prompts"]:
            n = p["name"]
            if n in data.get("concurrent_identical", {}):
                arr = data["concurrent_identical"][n]
                report["self_checks_" + label][n]["concurrent_identical_vs_seq"] = [cmp_one(data["sequential"][n], x) for x in arr]
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2)[:4000])
    print("wrote", args.out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--url", required=True)
    c.add_argument("--model", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--max-tokens", type=int, default=8)
    c.add_argument("--logprobs", type=int, default=5)
    c.set_defaults(fn=collect)
    cp = sub.add_parser("compare")
    cp.add_argument("--candidate", required=True)
    cp.add_argument("--reference", required=True)
    cp.add_argument("--out", required=True)
    cp.set_defaults(fn=compare)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
