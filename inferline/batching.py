"""Batching policy for the continuous-batching scheduler.

A micro-batch is formed greedily under a token budget: requests are ordered
by priority lane (interactive traffic first) then FIFO, and admitted while
``prompt_tokens + max_new_tokens`` fits the remaining budget. This mirrors how
production inference servers (vLLM, TensorRT-LLM) pack requests — the budget
bounds worst-case KV-cache usage per forward pass.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from enum import IntEnum
from time import monotonic


class Priority(IntEnum):
    """Scheduling lanes. Higher value = scheduled sooner."""

    BATCH = 0  #: throughput-oriented background traffic
    INTERACTIVE = 1  #: latency-sensitive traffic (e.g. streaming chat)


@dataclass
class QueuedRequest:
    """A request waiting in the scheduler queue."""

    request_id: str
    prompt_tokens: int
    max_new_tokens: int
    priority: Priority = Priority.BATCH
    arrival_time: float = field(default_factory=monotonic)

    @property
    def token_cost(self) -> int:
        """Worst-case tokens this request can occupy in a batch."""
        return self.prompt_tokens + self.max_new_tokens


@dataclass
class BatchingPolicy:
    """Knobs controlling micro-batch formation."""

    max_tokens_per_batch: int = 2048
    max_wait_ms: int = 20
    max_batch_requests: int = 64

    def __post_init__(self) -> None:
        if self.max_tokens_per_batch <= 0:
            raise ValueError("max_tokens_per_batch must be positive")
        if self.max_wait_ms < 0:
            raise ValueError("max_wait_ms must be non-negative")
        if self.max_batch_requests <= 0:
            raise ValueError("max_batch_requests must be positive")

    def order(self, queue: list[QueuedRequest]) -> list[QueuedRequest]:
        """Order waiting requests: priority lane first, then FIFO."""
        return sorted(queue, key=lambda r: (-r.priority.value, r.arrival_time))

    def batch_tokens(self, batch: list[QueuedRequest]) -> int:
        """Total worst-case tokens a formed batch occupies."""
        return sum(request.token_cost for request in batch)

    def remaining_budget(self, batch: list[QueuedRequest]) -> int:
        """Tokens left in the per-batch budget after ``batch``.

        Never negative: an oversized request admitted alone (see
        :meth:`form_batch`) reports zero remaining budget rather than
        a negative allowance, so callers can use the result directly
        as the budget for admitting anything else.
        """
        return max(0, self.max_tokens_per_batch - self.batch_tokens(batch))

    def total_token_cost(self, queue: list[QueuedRequest]) -> int:
        """Total token cost of every request in ``queue``.

        Lets callers compare the whole queue against the per-batch
        budget before packing, without forming a batch first. An
        empty queue costs zero.
        """
        return sum(request.token_cost for request in queue)

    def average_token_cost(self, queue: list[QueuedRequest]) -> float:
        """Average token cost per queued request (0.0 for an empty queue).

        Complements :meth:`total_token_cost`: together they let a
        caller tell whether a queue is heavy because it holds many
        small requests or a few large ones, before packing a batch.
        """
        if not queue:
            return 0.0
        return self.total_token_cost(queue) / len(queue)

    def median_token_cost(self, queue: list[QueuedRequest]) -> float:
        """Median token cost per queued request (0.0 for an empty queue).

        Complements :meth:`average_token_cost`: the median is not
        pulled up by one oversized request, so together they show
        whether a heavy queue is typical or just has an outlier.
        """
        if not queue:
            return 0.0
        costs = sorted(request.token_cost for request in queue)
        mid = len(costs) // 2
        if len(costs) % 2:
            return float(costs[mid])
        return (costs[mid - 1] + costs[mid]) / 2

    def count_by_priority(self, queue: list[QueuedRequest]) -> dict[Priority, int]:
        """Count queued requests per priority lane (empty lanes omitted)."""
        counts: dict[Priority, int] = {}
        for request in queue:
            counts[request.priority] = counts.get(request.priority, 0) + 1
        return counts

    def count_for_priority(
        self, queue: list[QueuedRequest], priority: Priority
    ) -> int:
        """Count of queued requests in one priority lane.

        The single-lane form of :meth:`count_by_priority`: handy
        when a caller only cares about one lane, for example how
        much interactive traffic is waiting, without building the
        full per-lane dict first. Returns 0 when the lane is empty.
        """
        return sum(1 for r in queue if r.priority == priority)

    def share_for_priority(
        self, queue: list[QueuedRequest], priority: Priority
    ) -> float:
        """Share of queued requests in one priority lane (0.0 if empty).

        The share form of :meth:`count_for_priority`: handy when a
        dashboard needs the fraction of waiting traffic that is
        interactive, comparable across queues of different sizes.
        """
        if not queue:
            return 0.0
        return self.count_for_priority(queue, priority) / len(queue)

    def token_cost_for_priority(
        self, queue: list[QueuedRequest], priority: Priority
    ) -> int:
        """Total token cost of queued requests in one priority lane.

        The cost form of :meth:`count_by_priority`: a lane can hold
        few requests yet dominate the batch budget, so capacity
        planning needs the summed cost per lane, not just the count.
        Returns 0 when the lane is empty.
        """
        return sum(r.token_cost for r in queue if r.priority == priority)

    def average_token_cost_for_priority(
        self, queue: list[QueuedRequest], priority: Priority
    ) -> float:
        """Average token cost of queued requests in one priority lane.

        The per-lane form of :meth:`average_token_cost`: a lane's
        total cost alone does not show whether it is a few large
        requests or many small ones, and the average separates the
        two. Returns 0.0 when the lane is empty.
        """
        costs = [r.token_cost for r in queue if r.priority == priority]
        if not costs:
            return 0.0
        return sum(costs) / len(costs)

    def median_token_cost_for_priority(
        self, queue: list[QueuedRequest], priority: Priority
    ) -> float:
        """Median token cost of queued requests in one priority lane.

        The per-lane form of :meth:`median_token_cost`: a lane's
        average can be pulled up by one oversized request, and the
        median shows the typical request a batch in that lane will
        actually carry. Returns 0.0 when the lane is empty.
        """
        costs = sorted(r.token_cost for r in queue if r.priority == priority)
        if not costs:
            return 0.0
        mid = len(costs) // 2
        if len(costs) % 2:
            return float(costs[mid])
        return (costs[mid - 1] + costs[mid]) / 2

    def largest_request(self, queue: list[QueuedRequest]) -> QueuedRequest | None:
        """The queued request with the highest token cost, or None if empty.

        Useful for spotting a head-of-line request that will consume
        most of a batch budget before packing starts.
        """
        if not queue:
            return None
        return max(queue, key=lambda r: r.token_cost)

    def largest_request_for_priority(
        self, queue: list[QueuedRequest], priority: Priority
    ) -> QueuedRequest | None:
        """The highest-cost queued request in one lane, or None if empty.

        The per-lane form of :meth:`largest_request`: the biggest
        request overall may sit in a lane the caller is not packing,
        and what blocks a lane's batch is its own largest request.
        Returns None when the lane has no queued requests.
        """
        lane = [r for r in queue if r.priority == priority]
        if not lane:
            return None
        return max(lane, key=lambda r: r.token_cost)

    def smallest_request(self, queue: list[QueuedRequest]) -> QueuedRequest | None:
        """The queued request with the lowest token cost, or None if empty.

        The counterpart to :meth:`largest_request`: together they show
        the spread of work waiting in the queue, which helps tell a
        queue of uniformly small requests from a mixed one.
        """
        if not queue:
            return None
        return min(queue, key=lambda r: r.token_cost)

    def smallest_request_for_priority(
        self, queue: list[QueuedRequest], priority: Priority
    ) -> QueuedRequest | None:
        """The lowest-cost queued request in one lane, or None if empty.

        The per-lane form of :meth:`smallest_request`: the smallest
        request overall may sit in a lane the caller is not packing,
        and a lane's cheapest request is the easiest one to fill a
        nearly-full batch with. Returns None when the lane is empty.
        """
        lane = [r for r in queue if r.priority == priority]
        if not lane:
            return None
        return min(lane, key=lambda r: r.token_cost)

    def token_cost_spread(self, queue: list[QueuedRequest]) -> int:
        """Difference between the largest and smallest queued token costs.

        Zero for an empty or single-request queue. A wide spread
        warns the packer that one batch may mix a request that nearly
        fills the budget with ones that barely use it, which changes
        how much room is left after the head of the batch is packed.
        """
        if len(queue) < 2:
            return 0
        costs = [r.token_cost for r in queue]
        return max(costs) - min(costs)

    def token_cost_spread_for_priority(
        self, queue: list[QueuedRequest], priority: Priority
    ) -> int:
        """Token-cost spread within one priority lane (0 if under two requests).

        The per-lane form of :meth:`token_cost_spread`: a wide spread
        inside a single lane warns the packer that lane mixes near-full
        requests with tiny ones, even when the whole queue looks even.
        """
        lane = [r for r in queue if r.priority == priority]
        if len(lane) < 2:
            return 0
        costs = [r.token_cost for r in lane]
        return max(costs) - min(costs)

    def token_cost_ratio(self, queue: list[QueuedRequest]) -> float:
        """Ratio of the largest to the smallest queued token cost.

        1.0 for an empty or single-request queue. The ratio form of
        :meth:`token_cost_spread`: a spread of 90 tokens means
        something different on small requests than on large ones,
        and the ratio shows that imbalance scale-free.
        """
        if len(queue) < 2:
            return 1.0
        costs = [r.token_cost for r in queue]
        smallest = min(costs)
        if smallest <= 0:
            return 1.0
        return max(costs) / smallest

    def token_cost_ratio_for_priority(
        self, queue: list[QueuedRequest], priority: Priority
    ) -> float:
        """Ratio of largest to smallest token cost within one priority lane.

        1.0 for an empty or single-request lane. The per-lane form of
        :meth:`token_cost_ratio`: a lane can look balanced overall
        while one priority mixes near-full requests with tiny ones.
        """
        lane = [r for r in queue if r.priority == priority]
        if len(lane) < 2:
            return 1.0
        costs = [r.token_cost for r in lane]
        smallest = min(costs)
        if smallest <= 0:
            return 1.0
        return max(costs) / smallest

    def share_token_cost_for_priority(
        self, queue: list[QueuedRequest], priority: Priority
    ) -> float:
        """Share of total queued token cost in one priority lane.

        The share form of :meth:`token_cost_for_priority`: a lane's
        raw cost alone does not show whether it dominates the batch
        budget or is a small slice, and the share makes that
        comparable across queues of different sizes. Returns 0.0
        when the queue is empty.
        """
        if not queue:
            return 0.0
        total = self.total_token_cost(queue)
        if not total:
            return 0.0
        return self.token_cost_for_priority(queue, priority) / total

    def prompt_token_share_for_priority(
        self, queue: list[QueuedRequest], priority: Priority
    ) -> float:
        """Share of total queued prompt tokens in one priority lane.

        Token cost mixes prompt and generation tokens together; the
        prompt-only share isolates how much of the queued context
        window a lane is holding, which is what drives prefill time.
        Returns 0.0 when the queue is empty.
        """
        if not queue:
            return 0.0
        total = sum(r.prompt_tokens for r in queue)
        if not total:
            return 0.0
        lane = sum(r.prompt_tokens for r in queue if r.priority == priority)
        return lane / total

    def completion_token_share_for_priority(
        self, queue: list[QueuedRequest], priority: Priority
    ) -> float:
        """Share of total queued completion tokens in one priority lane.

        The completion counterpart to
        :meth:`prompt_token_share_for_priority`: prompt share drives
        prefill time, while completion share drives decode time, and
        a lane can dominate one without dominating the other.
        Returns 0.0 when the queue is empty.
        """
        if not queue:
            return 0.0
        total = sum(r.max_new_tokens for r in queue)
        if not total:
            return 0.0
        lane = sum(r.max_new_tokens for r in queue if r.priority == priority)
        return lane / total

    def prompt_token_count_for_priority(
        self, queue: list[QueuedRequest], priority: Priority
    ) -> int:
        """Total queued prompt tokens in one priority lane.

        The count form of :meth:`prompt_token_share_for_priority`: a
        share shows how dominant a lane is, while the raw prompt count
        is what prefill budgeting needs to size a batch. Returns 0
        when the queue is empty or the lane has no requests.
        """
        return sum(r.prompt_tokens for r in queue if r.priority == priority)

    def completion_token_count_for_priority(
        self, queue: list[QueuedRequest], priority: Priority
    ) -> int:
        """Total queued completion tokens in one priority lane.

        The count form of :meth:`completion_token_share_for_priority`:
        a share shows how dominant a lane is, while the raw completion
        count is what decode budgeting needs to size a batch. Returns
        0 when the queue is empty or the lane has no requests.
        """
        return sum(r.max_new_tokens for r in queue if r.priority == priority)

    def average_prompt_tokens_for_priority(
        self, queue: list[QueuedRequest], priority: Priority
    ) -> float:
        """Average prompt tokens per request in one priority lane.

        Totals and shares show how big a lane is overall; the average
        shows whether that size comes from many small prompts or a few
        long ones, which is what prefill scheduling actually feels.
        Returns 0.0 when the lane has no requests.
        """
        lane = [r for r in queue if r.priority == priority]
        if not lane:
            return 0.0
        return sum(r.prompt_tokens for r in lane) / len(lane)

    def average_completion_tokens_for_priority(
        self, queue: list[QueuedRequest], priority: Priority
    ) -> float:
        """Average completion tokens per request in one priority lane.

        The completion-side companion to
        :meth:`average_prompt_tokens_for_priority`: it shows whether a
        lane's decode load comes from many short replies or a few long
        generations. Returns 0.0 when the lane has no requests.
        """
        lane = [r for r in queue if r.priority == priority]
        if not lane:
            return 0.0
        return sum(r.max_new_tokens for r in lane) / len(lane)

    def median_prompt_tokens_for_priority(
        self, queue: list[QueuedRequest], priority: Priority
    ) -> float:
        """Median prompt tokens per request in one priority lane.

        The median companion to
        :meth:`average_prompt_tokens_for_priority`: a single very long
        prompt can drag the average up, while the median shows the
        typical request a lane actually serves. Returns 0.0 when the
        lane has no requests.
        """
        lane = sorted(r.prompt_tokens for r in queue if r.priority == priority)
        if not lane:
            return 0.0
        mid = len(lane) // 2
        if len(lane) % 2:
            return float(lane[mid])
        return (lane[mid - 1] + lane[mid]) / 2

    def median_completion_tokens_for_priority(
        self, queue: list[QueuedRequest], priority: Priority
    ) -> float:
        """Median completion tokens per request in one priority lane.

        The completion-side companion to
        :meth:`median_prompt_tokens_for_priority`: one request asking
        for a very long generation can drag the lane average up, while
        the median shows the typical decode length. Returns 0.0 when
        the lane has no requests.
        """
        lane = sorted(r.max_new_tokens for r in queue if r.priority == priority)
        if not lane:
            return 0.0
        mid = len(lane) // 2
        if len(lane) % 2:
            return float(lane[mid])
        return (lane[mid - 1] + lane[mid]) / 2

    def token_cost_range_for_priority(
        self, queue: list[QueuedRequest], priority: Priority
    ) -> int:
        """Spread between the cheapest and priciest request in one lane.

        The lane form of :meth:`token_cost_spread`: a wide range in one
        priority lane warns that head-of-line packing will waste budget
        on that lane even when other lanes are uniform. Returns 0 when
        the lane has fewer than two requests.
        """
        costs = [r.token_cost for r in queue if r.priority == priority]
        if len(costs) < 2:
            return 0
        return max(costs) - min(costs)

    def prompt_token_range_for_priority(
        self, queue: list[QueuedRequest], priority: Priority
    ) -> int:
        """Spread between the shortest and longest prompt in one lane.

        The prompt-side companion to
        :meth:`token_cost_range_for_priority`: a wide prompt range in
        one priority lane warns that prefill work will be uneven even
        when total token costs look balanced. Returns 0 when the lane
        has fewer than two requests.
        """
        sizes = [r.prompt_tokens for r in queue if r.priority == priority]
        if len(sizes) < 2:
            return 0
        return max(sizes) - min(sizes)

    def completion_token_range_for_priority(
        self, queue: list[QueuedRequest], priority: Priority
    ) -> int:
        """Spread between the shortest and longest completion in one lane.

        The completion-side companion to
        :meth:`prompt_token_range_for_priority`: a wide completion
        range in one priority lane warns that decode time will be
        uneven even when prompts are uniform. Returns 0 when the lane
        has fewer than two requests.
        """
        sizes = [r.max_new_tokens for r in queue if r.priority == priority]
        if len(sizes) < 2:
            return 0
        return max(sizes) - min(sizes)

    def total_token_average_for_priority(
        self, queue: list[QueuedRequest], priority: Priority
    ) -> float:
        """Average total token cost of the requests in one lane.

        Combines the prompt and completion averages for one priority
        lane into the single per-request budget figure capacity
        planning uses. Returns 0.0 when the lane is empty.
        """
        costs = [r.token_cost for r in queue if r.priority == priority]
        if not costs:
            return 0.0
        return sum(costs) / len(costs)

    def total_tokens_for_priority(
        self, queue: list[QueuedRequest], priority: Priority
    ) -> int:
        """Total token cost of every request in one priority lane.

        The lane form of :meth:`total_token_cost`: a per-lane total
        is what admission control budgets against when one lane must
        not starve the others. Returns 0 when the lane is empty.
        """
        return sum(r.token_cost for r in queue if r.priority == priority)

    def min_total_tokens_for_priority(
        self, queue: list[QueuedRequest], priority: Priority
    ) -> int:
        """Smallest single-request token cost in one priority lane.

        The floor form of :meth:`total_tokens_for_priority`: a lane's
        cheapest request is the unit a scheduler can always fit into
        a partially filled batch. Returns 0 when the lane is empty.
        """
        costs = [r.token_cost for r in queue if r.priority == priority]
        return min(costs) if costs else 0

    def max_total_tokens_for_priority(
        self, queue: list[QueuedRequest], priority: Priority
    ) -> int:
        """Largest single-request token cost in one priority lane.

        The ceiling form of :meth:`total_tokens_for_priority`: a lane's
        priciest request is the worst case a batch budget has to absorb
        in one step. Returns 0 when the lane is empty.
        """
        costs = [r.token_cost for r in queue if r.priority == priority]
        return max(costs) if costs else 0

    def median_total_tokens_for_priority(
        self, queue: list[QueuedRequest], priority: Priority
    ) -> float:
        """Median total token cost per request in one priority lane.

        The median companion to :meth:`total_token_average_for_priority`:
        one oversized request can drag the lane average up, while the
        median shows the typical total cost a lane actually serves.
        Returns 0.0 when the lane has no requests.
        """
        lane = sorted(r.token_cost for r in queue if r.priority == priority)
        if not lane:
            return 0.0
        mid = len(lane) // 2
        if len(lane) % 2:
            return float(lane[mid])
        return (lane[mid - 1] + lane[mid]) / 2

    def total_token_range_for_priority(
        self, queue: list[QueuedRequest], priority: Priority
    ) -> int:
        """Gap between the largest and smallest total costs in a lane.

        Shows how uneven one priority lane is: zero means every
        request in the lane costs the same, while a large gap flags
        a lane mixing tiny and oversized requests. Returns 0 when
        the lane has fewer than two requests.
        """
        lane = [r.token_cost for r in queue if r.priority == priority]
        if len(lane) < 2:
            return 0
        return max(lane) - min(lane)

    def token_cost_stddev_for_priority(
        self, queue: list[QueuedRequest], priority: Priority
    ) -> float:
        """Population standard deviation of total costs in one lane.

        Complements :meth:`total_token_range_for_priority`: the range
        only reflects the two extremes, while the deviation shows how
        spread out the whole lane is, which is what decides whether a
        lane batches predictably. Returns 0.0 for an empty lane or a
        lane whose requests all cost the same.
        """
        lane = [r.token_cost for r in queue if r.priority == priority]
        if not lane:
            return 0.0
        mean = sum(lane) / len(lane)
        return (sum((cost - mean) ** 2 for cost in lane) / len(lane)) ** 0.5

    def token_cost_variance_for_priority(
        self, queue: list[QueuedRequest], priority: Priority
    ) -> float:
        """Population variance of total costs in one priority lane.

        The squared companion to :meth:`token_cost_stddev_for_priority`:
        variance is the form capacity models consume directly when they
        combine independent lanes. Returns 0.0 for an empty lane or a
        lane whose requests all cost the same.
        """
        lane = [r.token_cost for r in queue if r.priority == priority]
        if not lane:
            return 0.0
        mean = sum(lane) / len(lane)
        return sum((cost - mean) ** 2 for cost in lane) / len(lane)

    def token_cost_variance(self, queue: list[QueuedRequest]) -> float:
        """Population variance of total costs across the whole queue.

        The whole-queue companion to
        :meth:`token_cost_variance_for_priority`: a scheduler sizing a
        shared budget wants the spread over all waiting traffic, not
        just one lane. Returns 0.0 for an empty queue or a queue whose
        requests all cost the same.
        """
        costs = [r.token_cost for r in queue]
        if not costs:
            return 0.0
        mean = sum(costs) / len(costs)
        return sum((cost - mean) ** 2 for cost in costs) / len(costs)

    def token_cost_stddev(self, queue: list[QueuedRequest]) -> float:
        """Population standard deviation of total costs across the queue.

        The whole-queue companion to :meth:`token_cost_variance`:
        variance is the form capacity models consume, while the
        standard deviation is in token units, which is the form a
        scheduler compares directly against its per-batch budget.
        Returns 0.0 for an empty queue or a queue whose requests all
        cost the same.
        """
        return self.token_cost_variance(queue) ** 0.5

    def prompt_token_variance(self, queue: list[QueuedRequest]) -> float:
        """Population variance of prompt sizes across the whole queue.

        Total cost mixes prompt and completion budgets together; the
        prompt side alone is what prefill capacity is sized from, so
        its spread is worth reading on its own. Returns 0.0 for an
        empty queue or a queue whose prompts are all the same size.
        """
        sizes = [r.prompt_tokens for r in queue]
        if not sizes:
            return 0.0
        mean = sum(sizes) / len(sizes)
        return sum((size - mean) ** 2 for size in sizes) / len(sizes)

    def prompt_token_stddev(self, queue: list[QueuedRequest]) -> float:
        """Population standard deviation of prompt sizes in the queue.

        The square root of :meth:`prompt_token_variance`: variance is
        the form that composes in capacity math, while the standard
        deviation is in prompt-token units, which is the form a
        scheduler compares against its prefill budget. Returns 0.0 for
        an empty queue or a queue whose prompts are all the same size.
        """
        return self.prompt_token_variance(queue) ** 0.5

    def completion_token_variance(self, queue: list[QueuedRequest]) -> float:
        """Population variance of completion budgets across the queue.

        The completion-side companion to :meth:`prompt_token_variance`:
        prompt spread sizes prefill, while completion spread is what
        decode time and output budgeting vary with, so it is worth
        reading on its own. Returns 0.0 for an empty queue or a queue
        whose requests all reserve the same completion budget.
        """
        sizes = [r.max_new_tokens for r in queue]
        if not sizes:
            return 0.0
        mean = sum(sizes) / len(sizes)
        return sum((size - mean) ** 2 for size in sizes) / len(sizes)

    def completion_token_stddev(self, queue: list[QueuedRequest]) -> float:
        """Population standard deviation of completion budgets.

        The square root of :meth:`completion_token_variance`: variance
        composes in capacity math, while the standard deviation is in
        completion-token units, which is the form a scheduler compares
        against its decode budget. Returns 0.0 for an empty queue or a
        queue whose requests all reserve the same completion budget.
        """
        return self.completion_token_variance(queue) ** 0.5

    def total_token_variance(self, queue: list[QueuedRequest]) -> float:
        """Population variance of total token costs across the queue.

        Prompt spread and completion spread each size one phase; the
        total cost is what a whole request reserves end to end, so its
        variance is the number capacity planning actually feels.
        Returns 0.0 for an empty queue or a queue whose requests all
        cost the same in total.
        """
        sizes = [r.token_cost for r in queue]
        if not sizes:
            return 0.0
        mean = sum(sizes) / len(sizes)
        return sum((size - mean) ** 2 for size in sizes) / len(sizes)

    def total_token_stddev(self, queue: list[QueuedRequest]) -> float:
        """Population standard deviation of total token costs.

        The square root of :meth:`total_token_variance`: variance
        composes in capacity math, while the standard deviation is in
        total-token units, which is the form a scheduler compares
        against its per-batch budget. Returns 0.0 for an empty queue
        or a queue whose requests all cost the same in total.
        """
        return self.total_token_variance(queue) ** 0.5

    def total_token_mean_absolute_deviation(self, queue: list[QueuedRequest]) -> float:
        """Mean absolute deviation of total token costs across the queue.

        The average distance between each request's total cost and
        the queue mean: unlike :meth:`total_token_variance` it stays
        in total-token units and is not dominated by one oversized
        request, which makes it a steadier packing signal. Returns
        0.0 for an empty queue or uniform costs.
        """
        sizes = [r.token_cost for r in queue]
        if not sizes:
            return 0.0
        mean = sum(sizes) / len(sizes)
        return sum(abs(size - mean) for size in sizes) / len(sizes)

    def total_token_coefficient_of_variation(self, queue: list[QueuedRequest]) -> float:
        """Total-token spread relative to the mean total cost.

        The ratio of :meth:`total_token_stddev` to the mean total
        cost: the raw spread grows with request size, while this
        ratio is scale free, so a queue of small requests and a
        queue of large ones can be compared directly. Returns 0.0
        for an empty queue or uniform costs.
        """
        sizes = [r.token_cost for r in queue]
        if not sizes:
            return 0.0
        mean = sum(sizes) / len(sizes)
        if not mean:
            return 0.0
        return self.total_token_stddev(queue) / mean

    def total_token_median_absolute_deviation(self, queue: list[QueuedRequest]) -> float:
        """Median absolute deviation of total token costs across the queue.

        The median distance between each request's total cost and
        the median total cost: the median form is even steadier than
        :meth:`total_token_mean_absolute_deviation`, since one
        oversized request moves neither the centre nor the typical
        gap. Returns 0.0 for an empty queue or uniform costs.
        """
        sizes = [r.token_cost for r in queue]
        if not sizes:
            return 0.0
        centre = statistics.median(sizes)
        return float(statistics.median([abs(size - centre) for size in sizes]))

    def total_token_interquartile_range(self, queue: list[QueuedRequest]) -> float:
        """Interquartile range of total token costs across the queue.

        The gap between the third and first quartiles of total
        cost: it describes the spread of the middle half of the
        queue, so one oversized request cannot stretch it the way
        a plain range stretches. Returns 0.0 for an empty queue, a
        single request, or uniform costs.
        """
        sizes = [r.token_cost for r in queue]
        if len(sizes) < 2:
            return 0.0
        q1, _, q3 = statistics.quantiles(sizes, n=4, method="inclusive")
        return float(q3 - q1)

    def total_token_midhinge(self, queue: list[QueuedRequest]) -> float:
        """Midhinge of total token costs across the queue.

        The average of the first and third quartiles of total
        cost: a centre estimate that, unlike the mean cost, is
        not pulled by one oversized request. Returns 0.0 for an
        empty queue or a single request.
        """
        sizes = [r.token_cost for r in queue]
        if len(sizes) < 2:
            return 0.0
        q1, _, q3 = statistics.quantiles(sizes, n=4, method="inclusive")
        return float((q1 + q3) / 2.0)

    def total_token_trimean(self, queue: list[QueuedRequest]) -> float:
        """Trimean of total token costs across the queue.

        A weighted centre of total cost, (Q1 + 2 * median + Q3) / 4:
        it uses more of the distribution than the midhinge while
        still resisting one oversized request. Returns 0.0 for an
        empty queue or a single request.
        """
        sizes = [r.token_cost for r in queue]
        if len(sizes) < 2:
            return 0.0
        q1, median, q3 = statistics.quantiles(sizes, n=4, method="inclusive")
        return float((q1 + 2.0 * median + q3) / 4.0)

    def total_token_quartile_skewness(self, queue: list[QueuedRequest]) -> float:
        """Bowley skewness of total token costs across the queue.

        (Q3 + Q1 - 2 * median) / (Q3 - Q1): positive when a tail of
        oversized requests stretches the upper half further than the
        lower half. Returns 0.0 for an empty queue, a single request,
        or zero interquartile range.
        """
        sizes = [r.token_cost for r in queue]
        if len(sizes) < 2:
            return 0.0
        q1, median, q3 = statistics.quantiles(sizes, n=4, method="inclusive")
        spread = q3 - q1
        if spread == 0:
            return 0.0
        return float((q3 + q1 - 2.0 * median) / spread)

    def total_token_quartile_deviation(self, queue: list[QueuedRequest]) -> float:
        """Semi-interquartile range of total token costs in the queue.

        Half the distance between the first and third total-cost
        quartiles: a typical distance from the median request size
        that ignores the smallest and largest requests. Returns 0.0
        for an empty queue or a single request.
        """
        sizes = [r.token_cost for r in queue]
        if len(sizes) < 2:
            return 0.0
        q1, _, q3 = statistics.quantiles(sizes, n=4, method="inclusive")
        return float((q3 - q1) / 2.0)

    def total_token_interquartile_mean(self, queue: list[QueuedRequest]) -> float:
        """Mean total token cost of the middle half of the queue.

        Averages only requests between the first and third total-cost
        quartiles: a centre estimate for the typical request that
        ignores both the smallest and the oversized tail. Returns 0.0
        for an empty queue or a single request.
        """
        sizes = [r.token_cost for r in queue]
        if len(sizes) < 2:
            return 0.0
        q1, _, q3 = statistics.quantiles(sizes, n=4, method="inclusive")
        middle = [size for size in sizes if q1 <= size <= q3]
        if not middle:
            return 0.0
        return float(sum(middle) / len(middle))

    def largest_request_share(self, queue: list[QueuedRequest]) -> float:
        """Share of the queue's total token cost held by its largest request.

        A high share warns that one oversized request dominates the
        next batch and will squeeze out the smaller requests behind
        it, which is the head-of-line case the scheduler watches for.
        Returns 0.0 for an empty queue.
        """
        sizes = [r.token_cost for r in queue]
        if not sizes:
            return 0.0
        total = float(sum(sizes))
        if not total:
            return 0.0
        return float(max(sizes) / total)

    def smallest_request_share(self, queue: list[QueuedRequest]) -> float:
        """Share of the queue's total token cost held by its smallest request.

        The counterpart to :meth:`largest_request_share`: a share
        close to the largest one means the queue is made of evenly
        sized requests, while a tiny share means the smallest request
        is cheap filler next to much larger work. Returns 0.0 for an
        empty queue.
        """
        sizes = [r.token_cost for r in queue]
        if not sizes:
            return 0.0
        total = float(sum(sizes))
        if not total:
            return 0.0
        return float(min(sizes) / total)

    def request_share_range(self, queue: list[QueuedRequest]) -> float:
        """Gap between the largest and smallest request shares.

        Combines :meth:`largest_request_share` and
        :meth:`smallest_request_share` into one spread figure: near
        zero means evenly sized requests, while a wide gap means the
        queue mixes cheap filler with oversized work. Returns 0.0
        for an empty queue or a single request.
        """
        if len(queue) < 2:
            return 0.0
        return float(self.largest_request_share(queue) - self.smallest_request_share(queue))

    def median_request_share(self, queue: list[QueuedRequest]) -> float:
        """Median share of the queue's total token cost per request.

        The typical request's slice of the queue: unlike the largest
        or smallest share it ignores the extremes, so it shows what
        a middle-of-the-pack request costs relative to the whole
        queue. Returns 0.0 for an empty queue.
        """
        sizes = [r.token_cost for r in queue]
        if not sizes:
            return 0.0
        total = float(sum(sizes))
        if not total:
            return 0.0
        shares = sorted(size / total for size in sizes)
        return float(statistics.median(shares))

    def mean_request_share(self, queue: list[QueuedRequest]) -> float:
        """Mean share of the queue's total token cost per request.

        The average slice each request takes: it always equals one
        over the queue length for a non-empty queue, which makes it a
        handy baseline the median and largest shares can be read
        against. Returns 0.0 for an empty queue.
        """
        sizes = [r.token_cost for r in queue]
        if not sizes:
            return 0.0
        total = float(sum(sizes))
        if not total:
            return 0.0
        shares = [size / total for size in sizes]
        return float(sum(shares) / len(shares))

    def request_share_stddev(self, queue: list[QueuedRequest]) -> float:
        """Standard deviation of per-request shares of total cost.

        Spread around :meth:`mean_request_share`: near zero means
        every request takes a similar slice of the queue, while a
        high value means a few requests dominate. Returns 0.0 for an
        empty queue or a single request.
        """
        sizes = [r.token_cost for r in queue]
        if len(sizes) < 2:
            return 0.0
        total = float(sum(sizes))
        if not total:
            return 0.0
        shares = [size / total for size in sizes]
        return float(statistics.pstdev(shares))

    def request_share_variance(self, queue: list[QueuedRequest]) -> float:
        """Variance of per-request shares of total cost.

        The squared companion to :meth:`request_share_stddev`:
        useful when shares feed into a weighted score that expects
        variance rather than a deviation in share units. Returns
        0.0 for an empty queue or a single request.
        """
        sizes = [r.token_cost for r in queue]
        if len(sizes) < 2:
            return 0.0
        total = float(sum(sizes))
        if not total:
            return 0.0
        shares = [size / total for size in sizes]
        return float(statistics.pvariance(shares))

    def request_share_median_absolute_deviation(self, queue: list[QueuedRequest]) -> float:
        """Median absolute deviation of per-request shares of total cost.

        A robust spread around :meth:`median_request_share`: unlike
        the standard deviation it is not pulled around by one
        oversized request, so it reads as the typical wobble in
        request size. Returns 0.0 for an empty queue or a single
        request.
        """
        sizes = [r.token_cost for r in queue]
        if len(sizes) < 2:
            return 0.0
        total = float(sum(sizes))
        if not total:
            return 0.0
        shares = [size / total for size in sizes]
        centre = statistics.median(shares)
        return float(statistics.median([abs(s - centre) for s in shares]))

    def request_share_mean_absolute_deviation(self, queue: list[QueuedRequest]) -> float:
        """Mean absolute deviation of per-request shares of total cost.

        The average distance from :meth:`mean_request_share`: every
        request counts equally, so it reads as the typical gap
        between a request's share and the average share. Returns
        0.0 for an empty queue or a single request.
        """
        sizes = [r.token_cost for r in queue]
        if len(sizes) < 2:
            return 0.0
        total = float(sum(sizes))
        if not total:
            return 0.0
        shares = [size / total for size in sizes]
        centre = statistics.fmean(shares)
        return float(statistics.fmean([abs(s - centre) for s in shares]))

    def form_batch(self, queue: list[QueuedRequest]) -> list[QueuedRequest]:
        """Greedily pack the highest-priority requests into one micro-batch.

        The queue itself is not mutated; the caller removes the returned
        requests. Guarantees a non-empty batch whenever the queue is
        non-empty — an oversized head-of-line request is admitted alone so it
        can never starve.
        """
        if not queue:
            return []
        batch: list[QueuedRequest] = []
        budget = self.max_tokens_per_batch
        for request in self.order(queue):
            if len(batch) >= self.max_batch_requests:
                break
            if request.token_cost <= budget:
                batch.append(request)
                budget -= request.token_cost
            elif not batch:
                # Oversized head-of-line: admit alone to avoid starvation.
                batch.append(request)
                break
        return batch
