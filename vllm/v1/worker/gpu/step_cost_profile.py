# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Step costs over a grid of batch shapes, timed with dummy runs after capture.

Two kinds of step:
- decode: `num_decodes` requests of the uniform decode query length, on their
  captured graph, with per-request contexts from a context mix
- prefill: `prefill_tokens` new tokens split across `num_prefills` requests,
  with no cached context; sizes that fit a token-keyed CUDA graph are timed
  both on it and eagerly, because a prefill that shares its step with decodes
  may no longer fit the graph

A step with both is modelled as their sum (vllm/v1/core/sched/step_cost_model.py).
"""

import json
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from vllm.v1.worker.gpu.async_utils import StepTimingSample

DECODE_CONTEXT_LENS = (1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072)
PREFILL_TOKENS = (
    16, 64, 256, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288,
    16384, 32768,
)  # fmt: skip
PREFILL_REQUESTS = (1, 2, 4, 8)
CONTEXT_MIXES = ("uniform", "spread")


@dataclass
class ProfileConfig:
    """Grid of `VLLM_STEP_COST_PROFILE_CONFIG`, e.g.
    {"decode": {"context_lens": [8192], "context_mix": [{"name": "uniform"},
    {"name": "spread", "ratio": 8, "at": [32768]}]},
    "prefill": {"tokens": [512, 2048], "requests": [1, 4]}, "replays": 5,
    "report": {"tpot_ms": 4.75, "accept": 3.5}}"""

    decode_context_lens: tuple[int, ...] = DECODE_CONTEXT_LENS
    decode_batch_sizes: tuple[int, ...] | None = None
    """None: every captured decode batch size."""
    context_mix: tuple[dict[str, Any], ...] = ({"name": "uniform"},)
    """`uniform`: every request at the context. `spread`: contexts spaced
    geometrically so the longest is `ratio` times the shortest, at the same
    mean, at the contexts in `at` (default: all)."""
    prefill_tokens: tuple[int, ...] = PREFILL_TOKENS
    prefill_requests: tuple[int, ...] = PREFILL_REQUESTS
    replays: int = 5
    """Replays per point; the first is warm-up and is dropped."""
    report: dict[str, float] | None = None
    """{"tpot_ms": ..., "accept": ...}: log the capacity a decode batch
    leaves for prefill at this TPOT target and tokens per step."""

    @classmethod
    def from_json(cls, text: str | None) -> "ProfileConfig":
        if not text:
            return cls()
        raw = json.loads(text)
        unknown = set(raw) - {"decode", "prefill", "replays", "report"}
        decode = raw.get("decode", {})
        prefill = raw.get("prefill", {})
        unknown |= {f"decode.{k}" for k in decode} - {
            "decode.context_lens",
            "decode.batch_sizes",
            "decode.context_mix",
        }
        unknown |= {f"prefill.{k}" for k in prefill} - {
            "prefill.tokens",
            "prefill.requests",
        }
        if unknown:
            raise ValueError(f"Unknown step-cost profile settings: {sorted(unknown)}")
        mixes = tuple(decode.get("context_mix", cls.context_mix))
        for mix in mixes:
            if mix.get("name") not in CONTEXT_MIXES:
                raise ValueError(f"Unknown context mix {mix!r}")
        batch_sizes = decode.get("batch_sizes")
        return cls(
            decode_context_lens=tuple(
                decode.get("context_lens", DECODE_CONTEXT_LENS)
            ),
            decode_batch_sizes=(
                None
                if batch_sizes in (None, "captured")
                else tuple(int(n) for n in batch_sizes)
            ),
            context_mix=mixes,
            prefill_tokens=tuple(prefill.get("tokens", PREFILL_TOKENS)),
            prefill_requests=tuple(prefill.get("requests", PREFILL_REQUESTS)),
            replays=int(raw.get("replays", 5)),
            report=raw.get("report"),
        )


def make_contexts(mix: dict[str, Any], n: int, mean: int) -> tuple[int, ...]:
    """Per-request contexts of `n` decodes averaging `mean`."""
    if mix["name"] == "uniform" or n == 1:
        return (mean,) * n
    ratio = float(mix.get("ratio", 8.0))
    weights = [ratio ** (-0.5 + i / (n - 1)) for i in range(n)]
    scale = mean * n / sum(weights)
    return tuple(max(int(round(w * scale)), 1) for w in weights)


def split_tokens(tokens: int, num_reqs: int) -> list[int]:
    return [tokens // num_reqs + (i < tokens % num_reqs) for i in range(num_reqs)]


@dataclass(frozen=True, slots=True)
class StepPoint:
    kind: str
    num_decodes: int = 0
    decode_query_len: int = 0
    context_lens: tuple[int, ...] = field(default=())
    context_mix: str = "uniform"
    prefill_tokens: int = 0
    num_prefills: int = 0
    force_eager: bool = False

    def dummy_run_kwargs(self) -> dict[str, Any]:
        if self.kind == "decode":
            uniform = len(set(self.context_lens)) == 1
            return {
                "num_tokens": self.num_decodes * self.decode_query_len,
                "uniform_decode": True,
                "context_len": (
                    self.context_lens[0] if uniform else list(self.context_lens)
                ),
            }
        return {
            "num_tokens": self.prefill_tokens,
            "num_tokens_per_req": split_tokens(self.prefill_tokens, self.num_prefills),
            "context_len": 0,
            "force_eager": self.force_eager,
        }


def step_points(
    decode_shapes: Sequence[tuple[int, int]],
    decode_query_len: int,
    max_num_tokens: int,
    max_num_reqs: int,
    draft_slots: int,
    max_model_len: int,
    kv_token_capacity: int,
    token_graph_max: int = 0,
    config: ProfileConfig | None = None,
) -> Iterator[StepPoint]:
    """Grid points. Points whose KV would not fit the cache are skipped:
    serving never runs them, and wrapped block ids would share cached data and
    run unrealistically fast."""
    config = config or ProfileConfig()
    q = decode_query_len
    batch_sizes = sorted(
        {n for n, query_len in decode_shapes if query_len == q}
        if config.decode_batch_sizes is None
        else set(config.decode_batch_sizes)
    )
    for mix in config.context_mix:
        for c in mix.get("at", config.decode_context_lens):
            for n in batch_sizes:
                contexts = make_contexts(mix, n, c)
                if (
                    max(contexts) + q <= max_model_len
                    and sum(contexts) + n * q <= kv_token_capacity
                ):
                    yield StepPoint("decode", n, q, contexts, mix["name"])

    tokens = set(config.prefill_tokens)
    if token_graph_max:
        # Straddle the largest token-keyed graph.
        tokens |= {token_graph_max, token_graph_max + 8}
    for t in sorted(tokens):
        for r in config.prefill_requests:
            if (
                r > t
                or r > max_num_reqs
                or t + r * draft_slots > max_num_tokens
                or math.ceil(t / r) > max_model_len
                or t > kv_token_capacity
            ):
                continue
            yield StepPoint("prefill", prefill_tokens=t, num_prefills=r)
            if t <= token_graph_max:
                yield StepPoint(
                    "prefill", prefill_tokens=t, num_prefills=r, force_eager=True
                )


def summarize(point: StepPoint, samples: list[StepTimingSample]) -> dict[str, Any]:
    kept = samples[1:] or samples
    row: dict[str, Any] = {"kind": point.kind}
    if point.kind == "decode":
        row |= {
            "num_decodes": point.num_decodes,
            "decode_query_len": point.decode_query_len,
            "decode_context_len": int(round(np.mean(point.context_lens))),
            "context_mix": point.context_mix,
            "context_max": max(point.context_lens),
            "context_sum": sum(point.context_lens),
        }
    else:
        row |= {
            "num_prefills": point.num_prefills,
            "prefill_tokens": point.prefill_tokens,
            "chunk": point.prefill_tokens,
            "chunk_context_len": 0,
            "forced_eager": point.force_eager,
        }
    return row | {
        "forward_ms": float(np.median([s.forward_ms for s in kept])),
        "drafter_ms": float(np.median([s.drafter_ms for s in kept])),
        "num_target_tokens": kept[-1].num_target_tokens,
        "full_cudagraph": kept[-1].full_cudagraph,
        "cudagraph_mode": kept[-1].cudagraph_mode,
        "num_samples": len(kept),
    }


def report(
    rows: list[dict[str, Any]], meta: dict[str, Any], tpot_ms: float, accept: float
) -> list[str]:
    """What a decode batch leaves for prefill at a TPOT target."""
    from vllm.v1.core.sched.step_cost_model import StepCostModel, best_prefill_rate

    model = StepCostModel(rows, meta)
    q = model.decode_query_len
    step_ms = tpot_ms * accept
    max_tokens = int(meta.get("max_num_tokens", 1 << 30))
    uniform_rows = [
        r
        for r in rows
        if r["kind"] == "decode" and r.get("context_mix", "uniform") == "uniform"
    ]
    sizes = sorted({r["num_decodes"] for r in uniform_rows})
    contexts = sorted({r["decode_context_len"] for r in uniform_rows})
    lines = [
        f"Step budget {step_ms:.2f} ms = TPOT {tpot_ms} ms x {accept} tokens/step; "
        f"token graphs up to {model.token_graph_max} tokens"
    ]

    def max_batch(ctx: int) -> int:
        fits = [n for n in sizes if model.decode_ms(n, ctx) <= step_ms]
        return max(fits, default=0)

    lines.append(
        "Most decodes within budget by context: "
        + " ".join(f"{c // 1024}k:{max_batch(c)}" for c in contexts)
    )
    ctx = 8192 if 8192 in contexts else contexts[len(contexts) // 2]
    lines.append(
        f"At context {ctx // 1024}k: n, decode ms, ms/request, headroom ms, "
        "best chunk (tokens, stall ms, tokens/ms), stall <= 50 ms (tokens, tokens/ms)"
    )
    for n in sizes:
        d = model.decode_ms(n, ctx)
        if d > step_ms:
            break
        chunks = model.chunk_candidates(n, max_tokens - n * q)

        def cost(t: int, n: int = n) -> float:
            return model.prefill_ms(t, n)

        rate, chunk, stall = best_prefill_rate(d, step_ms, cost, chunks)
        rate50, chunk50, _ = best_prefill_rate(d, step_ms, cost, chunks, 50.0)
        lines.append(
            f"  n={n:3d} {d:6.2f} {d / n:5.2f} {step_ms - d:6.2f}  "
            f"({chunk}, {stall:.1f}, {rate:.2f})  ({chunk50}, {rate50:.2f})"
        )
    packed = {t: model.max_packed(t) for t in (256, 1024, 4096, 16384)}
    if any(v is not None for v in packed.values()):
        lines.append(
            "Requests per prefill within 10% of one: "
            + " ".join(f"{t}:{v}" for t, v in packed.items())
        )
    uniform = {(r["num_decodes"], r["decode_context_len"]): r for r in uniform_rows}
    spread: dict[int, list[float]] = {}
    for r in rows:
        if r["kind"] == "decode" and r.get("context_mix") == "spread":
            base = uniform.get((r["num_decodes"], r["decode_context_len"]))
            if base is not None and r["num_decodes"] > 1:
                ratio = (r["forward_ms"] + r["drafter_ms"]) / (
                    base["forward_ms"] + base["drafter_ms"]
                )
                spread.setdefault(r["decode_context_len"], []).append(ratio)
    if spread:
        lines.append(
            "Spread / uniform decode cost at the same mean context: "
            + " ".join(
                f"{c // 1024}k:{float(np.median(v)):.3f}"
                for c, v in sorted(spread.items())
            )
        )
    return lines


def write(path: str, meta: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    with open(path, "w") as f:
        json.dump({"meta": meta, "steps": rows}, f, indent=1)
