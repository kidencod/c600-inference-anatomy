#!/usr/bin/env python3
"""Minimal OpenAI-compatible benchmark client (stdlib only).

Measures streaming TTFT / ITL / output tokens / end-to-end latency for
/v1/completions (prompt = token-id list) against a local vLLM server.

Example:
  python3 bench/client_probe.py --url http://127.0.0.1:58000 --model deepseek-v41 \
      --input-len 512 --output-len 32 --concurrency 1 --requests 1 --out result.json
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import http.client
import json
import statistics as st
import threading
import time
import urllib.parse
import random


def percentile(xs, p):
    if not xs:
        return None
    ys = sorted(xs)
    k = min(len(ys) - 1, max(0, int(round((p / 100.0) * (len(ys) - 1)))))
    return ys[k]


def one_request(args, req_idx: int) -> dict:
    u = urllib.parse.urlparse(args.url)
    path = args.path or "/v1/completions"
    token_ids = [random.Random(args.seed + req_idx).randint(100, 10000) for _ in range(args.input_len)]
    body = {
        "model": args.model,
        "prompt": token_ids,
        "max_tokens": args.output_len,
        "temperature": args.temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
        "ignore_eos": True,
    }
    raw = json.dumps(body).encode()
    headers = {"Content-Type": "application/json", "Authorization": "Bearer EMPTY"}
    t0 = time.perf_counter()
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=args.timeout)
    result = {"req": req_idx, "ok": False, "ttft_s": None, "latency_s": None, "output_tokens": 0,
              "itl_ms": [], "tpot_ms": None, "error": None}
    try:
        conn.request("POST", path, body=raw, headers=headers)
        resp = conn.getresponse()
        if resp.status != 200:
            result["error"] = f"HTTP {resp.status}: {resp.read(500).decode('utf-8', 'replace')}"
            return result
        first_t = None
        chunk_times = []
        tokens = 0
        usage_tokens = None
        lines = resp
        while True:
            line = lines.readline()
            if not line:
                break
            line = line.strip()
            if not line or not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            try:
                obj = json.loads(data)
            except Exception:
                continue
            now = time.perf_counter()
            ch = (obj.get("choices") or [{}])[0]
            txt = ch.get("text")
            if txt:
                if first_t is None:
                    first_t = now
                else:
                    chunk_times.append(now)
                tokens += 1
            uobj = obj.get("usage") or {}
            if uobj.get("completion_tokens") is not None:
                usage_tokens = uobj["completion_tokens"]
        t1 = time.perf_counter()
        result["ok"] = True
        result["ttft_s"] = (first_t - t0) if first_t is not None else None
        result["latency_s"] = t1 - t0
        result["output_tokens"] = int(usage_tokens or tokens)
        if first_t is not None and len(chunk_times) > 0:
            its = []
            prev = first_t
            for x in chunk_times:
                its.append((x - prev) * 1000.0)
                prev = x
            result["itl_ms"] = its
        if result["output_tokens"] and result["ttft_s"] is not None and result["latency_s"] is not None:
            decode_t = max(1e-6, result["latency_s"] - result["ttft_s"])
            result["tpot_ms"] = 1000.0 * decode_t / max(1, result["output_tokens"] - 1)
    except Exception as e:  # noqa: BLE001
        result["error"] = f"{type(e).__name__}: {e}"
    finally:
        try:
            conn.close()
        except Exception:
            pass
    return result


def summarize(results: list[dict], wall: float) -> dict:
    ok = [r for r in results if r["ok"]]
    ttfts = [r["ttft_s"] for r in ok if r["ttft_s"] is not None]
    tps = [r["latency_s"] for r in ok]
    tpots = [r["tpot_ms"] for r in ok if r["tpot_ms"] is not None]
    out_toks = [r["output_tokens"] for r in ok]
    itls = [x for r in ok for x in r["itl_ms"]]
    s = {
        "total_requests": len(results), "ok": len(ok), "failed": len(results) - len(ok),
        "wall_s": wall,
        "input_tokens_per_req": None,
        "output_tokens_total": sum(out_toks),
        "output_toks_per_s_wall": (sum(out_toks) / wall) if wall > 0 else None,
        "ttft_s": {"median": st.median(ttfts) if ttfts else None, "p90": percentile(ttfts, 90), "p99": percentile(ttfts, 99)},
        "latency_s": {"median": st.median(tps) if tps else None, "p90": percentile(tps, 90), "p99": percentile(tps, 99)},
        "tpot_ms": {"median": st.median(tpots) if tpots else None, "p90": percentile(tpots, 90), "p99": percentile(tpots, 99)},
        "itl_ms": {"median": st.median(itls) if itls else None, "p90": percentile(itls, 90), "p99": percentile(itls, 99)},
    }
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:58000")
    ap.add_argument("--path", default="/v1/completions")
    ap.add_argument("--model", required=True)
    ap.add_argument("--input-len", type=int, default=128)
    ap.add_argument("--output-len", type=int, default=32)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--requests", type=int, default=1, help="total requests (>= concurrency)")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--label", default="")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.requests < args.concurrency:
        args.requests = args.concurrency
    t0 = time.perf_counter()
    results = []
    with cf.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
        futs = [ex.submit(one_request, args, i) for i in range(args.requests)]
        for f in cf.as_completed(futs):
            results.append(f.result())
    wall = time.perf_counter() - t0
    results.sort(key=lambda r: r["req"])
    summary = summarize(results, wall)
    summary["input_tokens_per_req"] = args.input_len
    summary["output_len_requested"] = args.output_len
    summary["concurrency"] = args.concurrency
    summary["label"] = args.label
    summary["timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    out = {"config": vars(args), "summary": summary, "requests": results}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
