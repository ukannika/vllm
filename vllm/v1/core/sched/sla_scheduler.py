# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A scheduler that derives its admission limit and prefill cadence from
TPOT and TTFT targets instead of fixed `max_num_active_seqs` /
`prefill_schedule_interval` settings.

See docs/design/sla_scheduler.md. Enable with
`--scheduler-cls vllm.v1.core.sched.sla_scheduler.SLAScheduler` and settings
in `VLLM_SLA_SCHEDULER_CONFIG`; `--max-num-seqs` becomes a ceiling and
`--max-num-batched-tokens` the token budget of a prefill step.
"""

import bisect
import itertools
import json
import math
import time
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, fields

import vllm.envs as envs
from vllm.logger import init_logger
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.step_cost_model import StepCostModel, median
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus

logger = init_logger(__name__)

TTFT_WINDOW_S = 60.0
_QUEUED = (RequestStatus.WAITING, RequestStatus.PREEMPTED)
# Steps of the two feedback loops per finished request (stochastic
# approximation): they set how fast the loops settle, not where.
TPOT_GAIN = 0.02
TTFT_GAIN = 0.02
# Bounds on the TPOT loop's scale of the step budget.
MAX_LOG_SCALE = math.log(4.0)


@dataclass
class SLAConfig:
    tpot_ms: float
    """Per-request TPOT target, met at `percentile` across requests."""
    percentile: float = 90.0
    ttft_s: float | None = None
    """Per-request TTFT target, met at `percentile` across requests, beyond the
    time the request's own uncached prefill takes on an idle engine."""
    max_relax: float = 1.0
    """While a request waits past the TTFT loop's threshold, steps may take
    up to this times the step budget, and the TPOT target of the requests
    decoding then loosens by as much. 1 keeps the TPOT target strict."""
    sla_window_s: float = 1200.0
    """Period over which the share of requests the step budget limited is
    measured."""
    profile_path: str | None = None
    """Step-cost table written by `VLLM_STEP_COST_PROFILE_PATH`."""
    log_interval_s: float = 10.0
    trace_path: str | None = None
    """If set, append each step's predicted and measured time as JSON lines."""

    @classmethod
    def from_json(cls, text: str) -> "SLAConfig":
        raw = json.loads(text)
        known = {f.name for f in fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"Unknown SLA scheduler settings: {sorted(unknown)}")
        return cls(**raw)


def quantile(values: Sequence[float], q: float) -> float:
    """Linear-interpolated quantile of `values` with q in [0, 1]."""
    ordered = sorted(values)
    pos = q * (len(ordered) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def decode_fit(
    decode_ms: Callable[[int], float], step_ms: float, max_reqs: int
) -> int:
    """Largest decode batch, at least one, whose steps `decode_ms(n)` fit
    `step_ms`. Every size is tried: measured step times are not monotone in
    the batch size, and a larger batch can fit where a smaller one does not."""
    return max(
        (n for n in range(2, max_reqs + 1) if decode_ms(n) <= step_ms), default=1
    )


def tail_step(over: bool, tail: float, gain: float) -> float:
    """One stochastic-approximation step (Robbins-Monro) toward the setting
    at which a share `tail` of the requests misses its target: -gain x
    (1 - tail) for a request that missed, +gain x tail for one that did not.
    The expected step is zero exactly where the miss rate is `tail`."""
    return gain * (tail - float(over))


def tpot_step(
    miss: bool, limited_share: float, limited_rate: float, tail: float, gain: float
) -> float:
    """Step of the log step-budget scale for one finished request.

    A miss lowers the scale whatever the load, so a budget too large for the
    load comes down even where it holds nothing back. A request that met its
    target raises it by its share of steps on which the budget limited
    something: where it limited nothing, a met target says nothing about a
    larger budget, which is what keeps light periods from winding it up.
    Those hits stand in for the whole window, so each counts 1 /
    `limited_rate`, the window's limited share: the window then misses at
    about `tail` overall rather than `tail` x `limited_rate`. The rate is
    floored at `tail`, so a hit never counts more than a miss; pass 1 to
    count hits once."""
    if miss:
        return -gain * (1.0 - tail)
    return gain * tail * limited_share / max(limited_rate, tail)


class DecodeCorrection:
    """Measured over profiled decode-only step time, per batch size. The
    profile is smooth in the batch size where measured steps are not: on
    DSv4.1-Flash TP4 MI355X five decodes ran 10% over the table and six 0%.
    A batch size with few samples uses the running ratio over all of them."""

    def __init__(
        self, window: int = 50, min_samples: int = 10, gain: float = 0.02
    ) -> None:
        self._window = window
        self._min_samples = min_samples
        self._gain = gain
        self._ratios: dict[int, deque[float]] = {}
        self._medians: dict[int, float] = {}
        self.overall = 1.0

    def add(self, num_decodes: int, ratio: float) -> None:
        ratio = min(max(ratio, 0.5), 2.0)
        self.overall += self._gain * (ratio - self.overall)
        ratios = self._ratios.setdefault(num_decodes, deque(maxlen=self._window))
        ratios.append(ratio)
        if len(ratios) >= self._min_samples:
            self._medians[num_decodes] = median(ratios)

    def scale(self, num_decodes: int) -> float:
        return self._medians.get(num_decodes, self.overall)


class PrefillCorrection:
    """Measured over profiled prefill cost, per chunk-size bucket, kept apart
    for steps with and without decodes and for steps on and off a token-keyed
    CUDA graph. A bucket with few samples falls back to the median over recent
    samples of the same kind of step.

    Chunks below the smallest profiled size get their own buckets: the tail
    of a mostly cached prompt is a few tokens with a fixed cost."""

    SMALL_CHUNKS = (16, 64, 256)

    def __init__(
        self, chunk_sizes: Sequence[int], window: int = 25, min_samples: int = 3
    ) -> None:
        self._edges = sorted(
            {*chunk_sizes, *(c for c in self.SMALL_CHUNKS if c < min(chunk_sizes))}
        )
        self._min_samples = min_samples
        self._ratios: dict[tuple[bool, bool, int], deque[float]] = {}
        self._medians: dict[tuple[bool, bool, int], float] = {}
        self._window = window
        self._recent = {kind: deque(maxlen=4 * window) for kind in (False, True)}
        self._fallback = {False: 1.0, True: 1.0}

    def _key(
        self, num_decodes: int, chunk: int, graphed: bool
    ) -> tuple[bool, bool, int]:
        bucket = min(bisect.bisect_left(self._edges, chunk), len(self._edges) - 1)
        return (num_decodes > 0, graphed, bucket)

    def add(
        self, num_decodes: int, chunk: int, ratio: float, graphed: bool = False
    ) -> None:
        ratio = min(max(ratio, 0.3), 3.0)
        key = self._key(num_decodes, chunk, graphed)
        ratios = self._ratios.setdefault(key, deque(maxlen=self._window))
        ratios.append(ratio)
        recent = self._recent[key[0]]
        recent.append(ratio)
        if len(ratios) >= self._min_samples:
            self._medians[key] = median(ratios)
        self._fallback[key[0]] = median(recent)

    def scale(self, num_decodes: int, chunk: int, graphed: bool = False) -> float:
        key = self._key(num_decodes, chunk, graphed)
        return self._medians.get(key, self._fallback[key[0]])

    def summary(self, with_decodes: bool) -> str:
        """Learned factors; `g` marks steps on a token-keyed graph."""
        return " ".join(
            f"{'g' if graphed else ''}{self._edges[bucket]}:{m:.2f}"
            for (decodes, graphed, bucket), m in sorted(self._medians.items())
            if decodes == with_decodes
        )


@dataclass
class _Account:
    uncached_tokens: int
    first_token_time: float | None = None
    last_token_time: float = 0.0
    num_output_tokens: int = 0
    # Whether the request's TTFT has been counted against the target: once,
    # when it first waits past the target or else at its first token.
    ttft_counted: bool = False
    # Steps planned while the request decoded, those on which the step
    # budget limited something, and those that carried forced prefill.
    num_steps: int = 0
    num_limited_steps: int = 0
    num_forced_steps: int = 0


@dataclass
class _StepPlan:
    scheduled_time: float
    num_decodes: int
    prefill_tokens: int
    num_prefills: int
    planned_chunk: int
    reserved_ms: float
    context: float | None
    graphed: bool
    raw_extra_ms: float
    forced: bool
    budget_ms: float
    admitted: int


class SLAScheduler(AsyncScheduler):
    """Async scheduler that sets the admission limit and prefill cadence from
    TPOT and TTFT targets met at a percentile.

    Every step has a time budget S = k x TPOT target x accepted tokens per
    step. At most N requests run, N the largest batch whose decode step, from
    the step-cost table corrected by measured steps, fits S; N replaces
    `max_num_active_seqs`. Prefill runs as one chunk of everything pending,
    up to the token budget, once a time credit -- S minus the measured time
    of each step -- covers what the chunk adds; prompts arriving meanwhile
    join it. A request that has waited past a threshold theta, beyond its
    own prefill, forces prefill onto the next steps: the chunk runs on
    credit borrowed from later steps, which repay it, so TPOT still averages
    within S.

    Two feedback loops, one per target, move only where a percentile is
    met. k falls on every TPOT miss and rises on requests that met TPOT
    while S limited something (`tpot_step`): N held a request back or
    prefill waited for the credit. theta falls on every TTFT miss and rises
    on every hit (`tail_step`), between 0 and the TTFT target. When the two
    targets cannot both be met, k keeps TPOT and theta ends at 0: prefill
    always runs, and TTFT misses beyond the percentile are what this TPOT
    target leaves at that load; the log says so.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        text = envs.VLLM_SLA_SCHEDULER_CONFIG
        if not text:
            raise ValueError("SLAScheduler needs VLLM_SLA_SCHEDULER_CONFIG")
        self.sla = SLAConfig.from_json(text)
        path = self.sla.profile_path or envs.VLLM_STEP_COST_PROFILE_PATH
        if not path:
            raise ValueError("SLAScheduler needs a step-cost profile_path")
        self.cost_model = StepCostModel.from_file(path)

        self.decode_tokens_per_req = 1 + self.num_spec_tokens
        if self.cost_model.decode_query_len != self.decode_tokens_per_req:
            logger.warning(
                "Step-cost profile decodes %d tokens per request, the server %d",
                self.cost_model.decode_query_len,
                self.decode_tokens_per_req,
            )
        self.token_ceiling = self.max_num_scheduled_tokens
        self.reqs_ceiling = self.max_num_active_reqs
        self.tpot_ms = self.sla.tpot_ms
        self.tail = 1.0 - self.sla.percentile / 100.0

        self.decode_correction = DecodeCorrection()
        self.prefill_correction = PrefillCorrection(self.cost_model.chunk_sizes)
        self.accepted_per_step = 1.0 + 0.5 * self.num_spec_tokens
        self.credit_ms = 0.0
        self.start_time = time.monotonic()
        self.decode_context: float | None = None
        self.kv_limit = self.reqs_ceiling

        # The TPOT loop: the log scale of the step budget, and the finished
        # requests of the SLA window with their limited shares.
        self.log_scale = 0.0
        self.window: deque[tuple[float, float, bool]] = deque()
        self.limited_sum = 0.0
        self.window_misses = 0
        # The TTFT loop: the wait that forces prefill.
        self.theta_s = self.sla.ttft_s
        self.ttfts: deque[tuple[float, float]] = deque()
        self.tpot_misses: deque[bool] = deque(maxlen=200)
        self.ttft_misses: deque[bool] = deque(maxlen=200)

        self.accounts: dict[str, _Account] = {}
        self.finished_tpots: deque[float] = deque(maxlen=200)
        self.step_budget_ms = self._budget_ms(False)
        self.admit_limit = self._fit_limit(self.step_budget_ms)
        self.max_num_active_reqs = self.admit_limit
        self.plans: dict[int, _StepPlan] = {}
        self.last_output_time = 0.0

        self.trace = (
            open(self.sla.trace_path, "a", buffering=1)  # noqa: SIM115
            if self.sla.trace_path
            else None
        )
        self.log_time = self.start_time
        self.log_steps = 0
        self.log_prefill_steps = 0
        self.log_forced_steps = 0
        self.log_held_steps = 0
        self.log_limited_steps = 0
        self.log_prefill_tokens = 0
        self.log_decodes = 0
        self.log_running = 0
        self.log_preemptions = 0
        logger.info(
            "SLA scheduler: TPOT p%g <= %.2f ms, TTFT %s, admission limit %d "
            "of %d, %d-token prefill steps, profile %s",
            self.sla.percentile,
            self.tpot_ms,
            "unbounded"
            if self.sla.ttft_s is None
            else f"<= {self.sla.ttft_s:g} s (steps up to "
            f"{self.sla.max_relax:g}x the budget to meet it)",
            self.admit_limit,
            self.reqs_ceiling,
            self.token_ceiling,
            path,
        )

    # ------------------------------------------------------------------ input

    def add_request(self, request: Request) -> None:
        if request.request_id not in self.requests:
            cached = self.kv_cache_manager.get_num_cached_tokens(request)
            replay = min(self.prefix_replay_tokens, cached)
            uncached = max(request.num_tokens - cached + replay, 1)
            self.accounts[request.request_id] = _Account(uncached_tokens=uncached)
        super().add_request(request)

    def _uncached(self, request: Request) -> int:
        account = self.accounts.get(request.request_id)
        if account is not None and not request.num_computed_tokens:
            return account.uncached_tokens
        return request.num_tokens - request.num_computed_tokens

    def _queued(self) -> Iterator[Request]:
        return (r for r in self.waiting if r.status in _QUEUED)

    # --------------------------------------------------------------- planning

    def _chunk_ms(self, num_decodes: int, chunk: int, num_prefills: int = 1) -> float:
        """Corrected time a prefill chunk adds to a step."""
        graphed = self.cost_model.graphed(num_decodes, chunk)
        return self.prefill_correction.scale(
            num_decodes, chunk, graphed
        ) * self.cost_model.prefill_ms(chunk, num_decodes, num_prefills)

    def _decode_ms(self, num_decodes: int, context: float | None) -> float:
        return self.decode_correction.scale(
            num_decodes
        ) * self.cost_model.decode_ms(num_decodes, context)

    def _budget_ms(self, forced: bool) -> float:
        """The step budget S, loosened by `max_relax` while prefill is
        forced."""
        relax = self.sla.max_relax if forced else 1.0
        return math.exp(self.log_scale) * self.tpot_ms * self.accepted_per_step * relax

    def _fit_limit(self, budget_ms: float) -> int:
        """The largest batch whose decode step fits the budget, and no more
        than the KV cache holds."""
        fit = decode_fit(
            lambda n: self._decode_ms(n, self.decode_context),
            budget_ms,
            self.reqs_ceiling,
        )
        return max(min(fit, self.kv_limit), 1)

    def _credit_cap(self, num_decodes: int) -> float:
        """Room for twice the largest chunk, so the chunk being saved for
        never sits exactly at the bound, and debt for one forced chunk."""
        return max(
            2.0 * self._chunk_ms(num_decodes, self.token_ceiling), self.step_budget_ms
        )

    def _pending_prefill(self, free_slots: int) -> tuple[int, int]:
        """Prefill tokens the next step could take, and how many requests they
        belong to: the running prefills plus the queue head that fits the
        free slots."""
        pending = 0
        count = 0
        for request in self.running:
            if request.is_prefill_chunk:
                pending += request.num_tokens - request.num_computed_tokens
                count += 1
        for request in itertools.islice(self._queued(), max(free_slots, 0)):
            pending += self._uncached(request)
            count += 1
        return pending, count

    def _solo_prefill_s(self, request: Request) -> float:
        """The request's own uncached prefill on an idle engine, which no
        schedule shortens."""
        account = self.accounts.get(request.request_id)
        uncached = account.uncached_tokens if account else self._uncached(request)
        solo_ms = self._chunk_ms(0, self.token_ceiling) / self.token_ceiling
        return uncached * solo_ms / 1000.0

    def _excess_ttft(self, request: Request, wall: float) -> float:
        """Time since arrival beyond the request's own prefill."""
        return max(wall - request.arrival_time - self._solo_prefill_s(request), 0.0)

    def _awaiting_first_token(self) -> Iterator[Request]:
        """Queued requests and running ones still in their first prefill."""
        return itertools.chain(
            self._queued(),
            (
                r
                for r in self.running
                if r.is_prefill_chunk and not r.num_output_tokens
            ),
        )

    def _scan_overdue(self) -> bool:
        """Whether a request awaiting its first token has waited past theta,
        which forces prefill. Each request past the TTFT target counts as a
        miss when first seen, so a growing queue shows before its requests
        reach a first token."""
        if self.sla.ttft_s is None:
            return False
        wall = time.time()
        forced = False
        for request in self._awaiting_first_token():
            excess = self._excess_ttft(request, wall)
            if excess < self.theta_s:
                continue
            forced = True
            if excess < self.sla.ttft_s:
                continue
            account = self.accounts.get(request.request_id)
            if account is not None and not account.ttft_counted:
                account.ttft_counted = True
                self._count_ttft(True)
        return forced

    def _choose_prefill(
        self, num_decodes: int, pending: int, num_prefills: int, forced: bool
    ) -> tuple[int, float]:
        """Prefill tokens for this step and the time they are expected to add,
        or (0, 0) for a decode-only step: all pending work up to the token
        budget, once the credit covers it, or when forced, as long as the
        debt stays within the credit's bound."""
        max_tokens = self.token_ceiling - num_decodes * self.decode_tokens_per_req
        if pending <= 0 or max_tokens <= 0:
            return 0, 0.0
        chunk = min(pending, max_tokens)
        if num_decodes == 0:
            return chunk, 0.0
        cost = self._chunk_ms(num_decodes, chunk, num_prefills)
        floor = -self._credit_cap(num_decodes) if forced else 0.0
        if self.credit_ms - cost >= floor:
            return chunk, cost
        return 0, 0.0

    def schedule(self, throttle_prefills: bool = False) -> SchedulerOutput:
        now = time.monotonic()
        decoding = [r for r in self.running if not r.is_prefill_chunk]
        num_decodes = len(decoding)
        context = (
            sum(r.num_computed_tokens for r in decoding) / num_decodes
            if num_decodes
            else None
        )
        if num_decodes:
            self.decode_context = context
        usage = self.kv_cache_manager.usage
        if self.running and usage > 0.0:
            self.kv_limit = max(int(len(self.running) / usage), 1)

        forced = self._scan_overdue()
        self.step_budget_ms = self._budget_ms(forced)
        self.admit_limit = self._fit_limit(self.step_budget_ms)
        self.max_num_active_reqs = self.admit_limit
        free_slots = self.admit_limit - len(self.running)
        held_back = free_slots <= 0 and next(self._queued(), None) is not None

        pending, num_prefills = self._pending_prefill(free_slots)
        chunk, reserved_ms = self._choose_prefill(
            num_decodes, pending, num_prefills, forced
        )
        deferred = num_decodes > 0 and pending > 0 and chunk == 0
        limited = held_back or deferred
        for request in decoding:
            account = self.accounts.get(request.request_id)
            if account is not None and account.first_token_time is not None:
                account.num_steps += 1
                account.num_limited_steps += limited
                account.num_forced_steps += forced

        if chunk > 0:
            self.running.sort(key=lambda r: r.is_prefill_chunk)
            self.max_num_scheduled_tokens = min(
                self.token_ceiling,
                num_decodes * self.decode_tokens_per_req + chunk,
            )
            output = super().schedule(False)
        else:
            self.prefill_capacity_bound = False
            output = super().schedule(True)
        self.max_num_scheduled_tokens = self.token_ceiling
        if output.preempted_req_ids:
            # The KV cache holds fewer requests than the limit admitted.
            self.log_preemptions += len(output.preempted_req_ids)
            self.kv_limit = max(min(self.kv_limit, len(self.running)), 1)

        if output.total_num_scheduled_tokens:
            decodes = 0
            prefill_tokens = 0
            prefills = 0
            for req_id, n in output.num_scheduled_tokens.items():
                request = self.requests[req_id]
                if n <= self.decode_tokens_per_req and request.num_output_tokens:
                    decodes += 1
                else:
                    prefill_tokens += n
                    prefills += 1
            if not (prefill_tokens and decodes):
                # Only a step with decodes settles the credit.
                reserved_ms = 0.0
            self.credit_ms -= reserved_ms
            self.plans[id(output)] = _StepPlan(
                now,
                decodes,
                prefill_tokens,
                prefills,
                chunk,
                reserved_ms,
                context,
                self.cost_model.graphed(decodes, prefill_tokens),
                self.cost_model.prefill_ms(prefill_tokens, decodes, max(prefills, 1)),
                forced and prefill_tokens > 0,
                self.step_budget_ms,
                len(output.scheduled_new_reqs),
            )
            self.log_held_steps += held_back
            self.log_limited_steps += limited
            self.log_running += len(self.running)
        return output

    # ------------------------------------------------------------- feedback

    def update_from_output(
        self,
        scheduler_output: SchedulerOutput,
        model_runner_output: ModelRunnerOutput,
    ):
        scheduled = [
            r
            for r in map(self.requests.get, scheduler_output.num_scheduled_tokens)
            if r is not None
        ]
        before = [r.num_output_tokens for r in scheduled]
        outputs = super().update_from_output(scheduler_output, model_runner_output)
        now = time.monotonic()
        plan = self.plans.pop(id(scheduler_output), None)
        if plan is not None:
            self._observe_step(now, plan)
        self._observe_requests(now, scheduled, before)
        if now - self.log_time >= self.sla.log_interval_s:
            self._log(now)
        return outputs

    def _observe_step(self, now: float, plan: _StepPlan) -> None:
        measured_ms = (now - max(self.last_output_time, plan.scheduled_time)) * 1000
        self.last_output_time = now
        decode_ms = self.cost_model.decode_ms(plan.num_decodes, plan.context)
        decode_scale = self.decode_correction.scale(plan.num_decodes)
        prefill_scale = self.prefill_correction.scale(
            plan.num_decodes, plan.prefill_tokens, plan.graphed
        )
        if self.trace is not None:
            predicted_ms = decode_scale * decode_ms + prefill_scale * plan.raw_extra_ms
            self.trace.write(
                json.dumps(
                    {
                        "t": round(now - self.start_time, 4),
                        "decodes": plan.num_decodes,
                        "context": (
                            None if plan.context is None else round(plan.context)
                        ),
                        "planned_chunk": plan.planned_chunk,
                        "prefill_tokens": plan.prefill_tokens,
                        "prefills": plan.num_prefills,
                        "graphed": plan.graphed,
                        "table_ms": round(decode_ms + plan.raw_extra_ms, 3),
                        "predicted_ms": round(predicted_ms, 3),
                        "measured_ms": round(measured_ms, 3),
                        "decode_scale": round(decode_scale, 4),
                        "prefill_scale": round(prefill_scale, 4),
                        "credit_ms": round(self.credit_ms, 2),
                        "budget_ms": round(plan.budget_ms, 3),
                        "scale": round(math.exp(self.log_scale), 4),
                        "theta_s": self.theta_s,
                        "limit": self.admit_limit,
                        "running": len(self.running),
                        "forced": plan.forced,
                        "waiting": len(self.waiting),
                        "admitted": plan.admitted,
                    }
                )
                + "\n"
            )
        if plan.prefill_tokens == 0 and decode_ms > 0:
            self.decode_correction.add(plan.num_decodes, measured_ms / decode_ms)
        elif plan.raw_extra_ms > 0:
            extra_ms = max(measured_ms - decode_scale * decode_ms, 0.0)
            self.prefill_correction.add(
                plan.num_decodes,
                plan.prefill_tokens,
                extra_ms / plan.raw_extra_ms,
                plan.graphed,
            )
        if plan.num_decodes:
            self.credit_ms += plan.budget_ms - measured_ms + plan.reserved_ms
            cap = self._credit_cap(plan.num_decodes)
            self.credit_ms = min(max(self.credit_ms, -cap), cap)
        self.log_steps += 1
        self.log_prefill_steps += plan.prefill_tokens > 0
        self.log_forced_steps += plan.forced
        self.log_prefill_tokens += plan.prefill_tokens
        self.log_decodes += plan.num_decodes

    def _observe_requests(
        self, now: float, scheduled: list[Request], before: list[int]
    ) -> None:
        gained = 0
        decoding = 0
        for request, prev in zip(scheduled, before):
            account = self.accounts.get(request.request_id)
            if account is None:
                continue
            g = request.num_output_tokens
            if g > prev:
                if account.first_token_time is None:
                    account.first_token_time = now
                    if self.sla.ttft_s is not None:
                        excess = self._excess_ttft(request, time.time())
                        self.ttfts.append((now, excess))
                        if not account.ttft_counted:
                            account.ttft_counted = True
                            self._count_ttft(excess >= self.sla.ttft_s)
                elif prev > 0:
                    gained += g - prev
                    decoding += 1
                account.last_token_time = now
                account.num_output_tokens = g
            if request.is_finished():
                self._finish(self.accounts.pop(request.request_id))
        if decoding:
            self.accepted_per_step += 0.01 * (
                gained / decoding - self.accepted_per_step
            )

    def _finish(self, account: _Account) -> None:
        g = account.num_output_tokens
        if g < 2 or account.first_token_time is None:
            return
        decode_s = account.last_token_time - account.first_token_time
        tpot = decode_s * 1000 / (g - 1)
        self.finished_tpots.append(tpot)
        steps = account.num_steps
        if steps == 0:
            return
        relax = 1.0 + (self.sla.max_relax - 1.0) * account.num_forced_steps / steps
        self._count_tpot(
            account.last_token_time,
            tpot > self.tpot_ms * relax,
            account.num_limited_steps / steps,
        )

    def _count_tpot(self, end_time: float, miss: bool, limited_share: float) -> None:
        """Move the step budget scale by one finished request."""
        self.tpot_misses.append(miss)
        self.window.append((end_time, limited_share, miss))
        self.limited_sum += limited_share
        self.window_misses += miss
        while self.window[0][0] < end_time - self.sla.sla_window_s:
            _, old_share, old_miss = self.window.popleft()
            self.limited_sum -= old_share
            self.window_misses -= old_miss
        # Hits carry the window's share of the budget only while the window
        # is within it: savings already made can be spent, not ones expected.
        under_budget = self.window_misses < self.tail * len(self.window)
        rate = self.limited_sum / len(self.window) if under_budget else 1.0
        self.log_scale += tpot_step(miss, limited_share, rate, self.tail, TPOT_GAIN)
        self.log_scale = min(max(self.log_scale, -MAX_LOG_SCALE), MAX_LOG_SCALE)

    def _count_ttft(self, over: bool) -> None:
        """Move the forcing threshold by one request's TTFT."""
        self.ttft_misses.append(over)
        ttft_s = self.sla.ttft_s
        step = ttft_s * tail_step(over, self.tail, TTFT_GAIN)
        self.theta_s = min(max(self.theta_s + step, 0.0), ttft_s)

    def _log(self, now: float) -> None:
        for req_id in [r for r in self.accounts if r not in self.requests]:
            del self.accounts[req_id]
        steps = max(self.log_steps, 1)
        recent = list(self.finished_tpots)
        while self.ttfts and self.ttfts[0][0] < now - TTFT_WINDOW_S:
            self.ttfts.popleft()
        ttfts = [ttft for _, ttft in self.ttfts]

        def miss_rate(misses: deque[bool]) -> float:
            return 100.0 * sum(misses) / max(len(misses), 1)

        done = len(self.window)
        ttft_note = ""
        if (
            self.sla.ttft_s is not None
            and self.theta_s == 0.0
            and miss_rate(self.ttft_misses) > 100.0 * self.tail
        ):
            ttft_note = " TTFT target not met at this TPOT target and load"
        logger.info(
            "SLA: limit=%d(kv %d, held %.0f%%, limited %.0f%%) running=%.1f "
            "decodes=%.1f waiting=%d S=%.2fms(k %.3f) credit=%.0fms "
            "theta=%s window(%d done, limited %.0f%%: tpot misses %.1f%% of "
            "%.0f%% allowed) misses(last 200: tpot %.0f%% ttft %.0f%%) "
            "ttft_excess_p%g(60s)=%.1fs preempted=%d prefill_steps=%.0f%%"
            "(forced %.0f%%) prefill_tokens/step=%.0f accept=%.2f "
            "decode_scale=%.2f prefill_scale(mixed %s | alone %s) "
            "p%g_tpot=%.2fms%s",
            self.admit_limit,
            self.kv_limit,
            100.0 * self.log_held_steps / steps,
            100.0 * self.log_limited_steps / steps,
            self.log_running / steps,
            self.log_decodes / steps,
            len(self.waiting),
            self.step_budget_ms,
            math.exp(self.log_scale),
            self.credit_ms,
            "-" if self.theta_s is None else f"{self.theta_s:.2f}s",
            done,
            100.0 * self.limited_sum / max(done, 1),
            100.0 * self.window_misses / max(done, 1),
            100.0 * self.tail,
            miss_rate(self.tpot_misses),
            miss_rate(self.ttft_misses),
            self.sla.percentile,
            quantile(ttfts, 1.0 - self.tail) if ttfts else 0.0,
            self.log_preemptions,
            100.0 * self.log_prefill_steps / steps,
            100.0 * self.log_forced_steps / steps,
            self.log_prefill_tokens / max(self.log_prefill_steps, 1),
            self.accepted_per_step,
            self.decode_correction.overall,
            self.prefill_correction.summary(True) or "-",
            self.prefill_correction.summary(False) or "-",
            self.sla.percentile,
            quantile(recent, 1.0 - self.tail) if recent else 0.0,
            ttft_note,
        )
        self.log_time = now
        self.log_steps = self.log_prefill_steps = self.log_decodes = 0
        self.log_forced_steps = self.log_held_steps = self.log_limited_steps = 0
        self.log_running = self.log_prefill_tokens = self.log_preemptions = 0
