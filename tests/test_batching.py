"""Tests for the batching policy."""

import pytest

from inferline.batching import BatchingPolicy, Priority, QueuedRequest


def make_request(rid, prompt_tokens=10, max_new_tokens=10, priority=Priority.BATCH):
    return QueuedRequest(
        request_id=rid,
        prompt_tokens=prompt_tokens,
        max_new_tokens=max_new_tokens,
        priority=priority,
    )


def test_empty_queue_gives_empty_batch():
    assert BatchingPolicy().form_batch([]) == []


def test_batch_respects_token_budget():
    policy = BatchingPolicy(max_tokens_per_batch=100)
    queue = [make_request(f"r{i}", prompt_tokens=30, max_new_tokens=20) for i in range(5)]
    batch = policy.form_batch(queue)
    # each request costs 50 tokens; budget 100 -> 2 requests
    assert [r.request_id for r in batch] == ["r0", "r1"]


def test_priority_lane_goes_first():
    policy = BatchingPolicy(max_tokens_per_batch=60)
    queue = [
        make_request("batch-1", prompt_tokens=25, max_new_tokens=25),
        make_request("interactive-1", prompt_tokens=25, max_new_tokens=25,
                     priority=Priority.INTERACTIVE),
    ]
    batch = policy.form_batch(queue)
    # budget 60 fits only one 50-token request; interactive wins
    assert [r.request_id for r in batch] == ["interactive-1"]


def test_fifo_within_lane():
    policy = BatchingPolicy(max_tokens_per_batch=1000)
    queue = [make_request(f"r{i}") for i in range(3)]
    # reverse arrival order artificially
    queue[0].arrival_time = 3.0
    queue[1].arrival_time = 1.0
    queue[2].arrival_time = 2.0
    batch = policy.form_batch(queue)
    assert [r.request_id for r in batch] == ["r1", "r2", "r0"]


def test_oversized_request_admitted_alone_no_starvation():
    policy = BatchingPolicy(max_tokens_per_batch=100)
    queue = [make_request("huge", prompt_tokens=500, max_new_tokens=500)]
    batch = policy.form_batch(queue)
    assert [r.request_id for r in batch] == ["huge"]


def test_does_not_mutate_queue():
    policy = BatchingPolicy(max_tokens_per_batch=50)
    queue = [make_request("r0", prompt_tokens=25, max_new_tokens=25)]
    policy.form_batch(queue)
    assert len(queue) == 1


def test_max_batch_requests_caps_batch():
    policy = BatchingPolicy(max_tokens_per_batch=1000, max_batch_requests=2)
    queue = [make_request(f"r{i}") for i in range(5)]
    batch = policy.form_batch(queue)
    assert [r.request_id for r in batch] == ["r0", "r1"]


def test_invalid_policy_rejected():
    with pytest.raises(ValueError):
        BatchingPolicy(max_tokens_per_batch=0)
    with pytest.raises(ValueError):
        BatchingPolicy(max_wait_ms=-1)


def test_remaining_budget_counts_down_and_never_goes_negative():
    policy = BatchingPolicy(max_tokens_per_batch=100)
    assert policy.remaining_budget([]) == 100
    batch = [make_request("r0", prompt_tokens=30, max_new_tokens=20)]
    assert policy.remaining_budget(batch) == 50
    batch.append(make_request("r1", prompt_tokens=30, max_new_tokens=20))
    assert policy.remaining_budget(batch) == 0
    # An oversized request admitted alone clamps at zero, not negative.
    oversized = [make_request("big", prompt_tokens=150, max_new_tokens=50)]
    assert policy.remaining_budget(oversized) == 0


def test_count_by_priority_tallies_lanes():
    policy = BatchingPolicy()
    queue = [
        make_request("r0"),
        make_request("r1", priority=Priority.INTERACTIVE),
        make_request("r2", priority=Priority.INTERACTIVE),
    ]
    assert policy.count_by_priority(queue) == {
        Priority.BATCH: 1,
        Priority.INTERACTIVE: 2,
    }
    assert policy.count_by_priority([]) == {}


def test_token_cost_for_priority_sums_one_lane():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", prompt_tokens=30, max_new_tokens=20),
        make_request("r1", priority=Priority.INTERACTIVE,
                     prompt_tokens=10, max_new_tokens=5),
        make_request("r2", priority=Priority.INTERACTIVE,
                     prompt_tokens=20, max_new_tokens=10),
    ]
    assert policy.token_cost_for_priority(queue, Priority.BATCH) == 50
    assert policy.token_cost_for_priority(queue, Priority.INTERACTIVE) == 45
    assert policy.token_cost_for_priority([], Priority.BATCH) == 0


def test_total_token_cost_sums_queue():
    policy = BatchingPolicy()
    assert policy.total_token_cost([]) == 0
    queue = [
        make_request("r0", prompt_tokens=30, max_new_tokens=20),
        make_request("r1", prompt_tokens=10, max_new_tokens=5),
    ]
    assert policy.total_token_cost(queue) == 65


def test_largest_request_picks_highest_token_cost():
    policy = BatchingPolicy()
    assert policy.largest_request([]) is None
    queue = [
        make_request("r0", prompt_tokens=10, max_new_tokens=5),
        make_request("r1", prompt_tokens=40, max_new_tokens=20),
        make_request("r2", prompt_tokens=20, max_new_tokens=10),
    ]
    assert policy.largest_request(queue).request_id == "r1"


def test_smallest_request_picks_lowest_token_cost():
    policy = BatchingPolicy()
    assert policy.smallest_request([]) is None
    queue = [
        make_request("r0", prompt_tokens=10, max_new_tokens=5),
        make_request("r1", prompt_tokens=40, max_new_tokens=20),
        make_request("r2", prompt_tokens=20, max_new_tokens=10),
    ]
    assert policy.smallest_request(queue).request_id == "r0"


def test_average_token_cost_averages_queue():
    policy = BatchingPolicy()
    assert policy.average_token_cost([]) == 0.0
    queue = [
        make_request("r0", prompt_tokens=30, max_new_tokens=20),
        make_request("r1", prompt_tokens=10, max_new_tokens=5),
    ]
    assert policy.average_token_cost(queue) == 32.5


def test_median_token_cost_ignores_outlier_pull():
    policy = BatchingPolicy()
    assert policy.median_token_cost([]) == 0.0
    queue = [
        make_request("r0", prompt_tokens=10, max_new_tokens=5),
        make_request("r1", prompt_tokens=20, max_new_tokens=10),
        make_request("r2", prompt_tokens=90, max_new_tokens=10),
    ]
    assert policy.median_token_cost(queue) == 30.0
    queue.append(make_request("r3", prompt_tokens=30, max_new_tokens=10))
    assert policy.median_token_cost(queue) == 35.0

def test_count_for_priority_counts_one_lane():
    policy = BatchingPolicy()
    queue = [
        make_request("r0"),
        make_request("r1", priority=Priority.INTERACTIVE),
        make_request("r2", priority=Priority.INTERACTIVE),
    ]
    assert policy.count_for_priority(queue, Priority.BATCH) == 1
    assert policy.count_for_priority(queue, Priority.INTERACTIVE) == 2
    assert policy.count_for_priority([], Priority.BATCH) == 0


def test_share_for_priority_measures_lane_fraction():
    policy = BatchingPolicy()
    queue = [
        make_request("r0"),
        make_request("r1", priority=Priority.INTERACTIVE),
        make_request("r2", priority=Priority.INTERACTIVE),
        make_request("r3", priority=Priority.INTERACTIVE),
    ]
    assert policy.share_for_priority(queue, Priority.BATCH) == 0.25
    assert policy.share_for_priority(queue, Priority.INTERACTIVE) == 0.75
    assert policy.share_for_priority([], Priority.BATCH) == 0.0


def test_average_token_cost_for_priority_averages_one_lane():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", prompt_tokens=30, max_new_tokens=20),
        make_request("r1", priority=Priority.INTERACTIVE, prompt_tokens=10, max_new_tokens=5),
        make_request("r2", priority=Priority.INTERACTIVE, prompt_tokens=20, max_new_tokens=10),
    ]
    assert policy.average_token_cost_for_priority(queue, Priority.BATCH) == 50.0
    assert policy.average_token_cost_for_priority(queue, Priority.INTERACTIVE) == 22.5
    assert policy.average_token_cost_for_priority([], Priority.BATCH) == 0.0


def test_median_token_cost_for_priority_medians_one_lane():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", prompt_tokens=90, max_new_tokens=10),
        make_request("r1", priority=Priority.INTERACTIVE, prompt_tokens=10, max_new_tokens=5),
        make_request("r2", priority=Priority.INTERACTIVE, prompt_tokens=20, max_new_tokens=10),
        make_request("r3", priority=Priority.INTERACTIVE, prompt_tokens=90, max_new_tokens=10),
    ]
    assert policy.median_token_cost_for_priority(queue, Priority.BATCH) == 100.0
    assert policy.median_token_cost_for_priority(queue, Priority.INTERACTIVE) == 30.0
    assert policy.median_token_cost_for_priority([], Priority.BATCH) == 0.0


def test_largest_request_for_priority_picks_lane_max():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", prompt_tokens=90, max_new_tokens=10),
        make_request("r1", priority=Priority.INTERACTIVE, prompt_tokens=10, max_new_tokens=5),
        make_request("r2", priority=Priority.INTERACTIVE, prompt_tokens=40, max_new_tokens=10),
    ]
    assert policy.largest_request_for_priority(queue, Priority.BATCH).request_id == "r0"
    assert policy.largest_request_for_priority(queue, Priority.INTERACTIVE).request_id == "r2"
    assert policy.largest_request_for_priority([], Priority.BATCH) is None


def test_smallest_request_for_priority_picks_lane_min():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", prompt_tokens=10, max_new_tokens=5),
        make_request("r1", priority=Priority.INTERACTIVE, prompt_tokens=40, max_new_tokens=10),
        make_request("r2", priority=Priority.INTERACTIVE, prompt_tokens=20, max_new_tokens=10),
    ]
    assert policy.smallest_request_for_priority(queue, Priority.BATCH).request_id == "r0"
    assert policy.smallest_request_for_priority(queue, Priority.INTERACTIVE).request_id == "r2"
    assert policy.smallest_request_for_priority([], Priority.BATCH) is None


def test_token_cost_spread_measures_queue_range():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", prompt_tokens=10, max_new_tokens=5),
        make_request("r1", prompt_tokens=40, max_new_tokens=10),
        make_request("r2", prompt_tokens=20, max_new_tokens=10),
    ]
    assert policy.token_cost_spread(queue) == 35
    assert policy.token_cost_spread(queue[:1]) == 0
    assert policy.token_cost_spread([]) == 0


def test_token_cost_spread_for_priority_measures_lane_range():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", prompt_tokens=10, max_new_tokens=5),
        make_request("r1", priority=Priority.INTERACTIVE, prompt_tokens=40, max_new_tokens=10),
        make_request("r2", priority=Priority.INTERACTIVE, prompt_tokens=20, max_new_tokens=10),
    ]
    assert policy.token_cost_spread_for_priority(queue, Priority.BATCH) == 0
    assert policy.token_cost_spread_for_priority(queue, Priority.INTERACTIVE) == 20
    assert policy.token_cost_spread_for_priority([], Priority.BATCH) == 0


def test_token_cost_ratio_measures_size_imbalance():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", prompt_tokens=10, max_new_tokens=5),
        make_request("r1", prompt_tokens=40, max_new_tokens=10),
        make_request("r2", prompt_tokens=20, max_new_tokens=10),
    ]
    assert policy.token_cost_ratio(queue) == 50 / 15
    assert policy.token_cost_ratio(queue[:1]) == 1.0
    assert policy.token_cost_ratio([]) == 1.0

def test_token_cost_ratio_for_priority_measures_lane_imbalance():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", prompt_tokens=10, max_new_tokens=5),
        make_request("r1", priority=Priority.INTERACTIVE, prompt_tokens=40, max_new_tokens=10),
        make_request("r2", priority=Priority.INTERACTIVE, prompt_tokens=20, max_new_tokens=10),
    ]
    assert policy.token_cost_ratio_for_priority(queue, Priority.BATCH) == 1.0
    assert policy.token_cost_ratio_for_priority(queue, Priority.INTERACTIVE) == 50 / 30
    assert policy.token_cost_ratio_for_priority([], Priority.BATCH) == 1.0

def test_share_token_cost_for_priority_measures_lane_budget_share():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", prompt_tokens=10, max_new_tokens=5),
        make_request("r1", priority=Priority.INTERACTIVE, prompt_tokens=40, max_new_tokens=10),
        make_request("r2", priority=Priority.INTERACTIVE, prompt_tokens=20, max_new_tokens=10),
    ]
    assert policy.share_token_cost_for_priority(queue, Priority.BATCH) == 15 / 95
    assert policy.share_token_cost_for_priority(queue, Priority.INTERACTIVE) == 80 / 95
    assert policy.share_token_cost_for_priority([], Priority.BATCH) == 0.0


def test_prompt_token_share_for_priority_measures_lane_context_share():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", prompt_tokens=10, max_new_tokens=5),
        make_request("r1", priority=Priority.INTERACTIVE, prompt_tokens=40, max_new_tokens=10),
        make_request("r2", priority=Priority.INTERACTIVE, prompt_tokens=20, max_new_tokens=10),
    ]
    assert policy.prompt_token_share_for_priority(queue, Priority.BATCH) == 10 / 70
    assert policy.prompt_token_share_for_priority(queue, Priority.INTERACTIVE) == 60 / 70
    assert policy.prompt_token_share_for_priority([], Priority.BATCH) == 0.0


def test_completion_token_share_for_priority_measures_lane_decode_share():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", prompt_tokens=10, max_new_tokens=5),
        make_request("r1", priority=Priority.INTERACTIVE, prompt_tokens=40, max_new_tokens=10),
        make_request("r2", priority=Priority.INTERACTIVE, prompt_tokens=20, max_new_tokens=10),
    ]
    assert policy.completion_token_share_for_priority(queue, Priority.BATCH) == 5 / 25
    assert policy.completion_token_share_for_priority(queue, Priority.INTERACTIVE) == 20 / 25
    assert policy.completion_token_share_for_priority([], Priority.BATCH) == 0.0


def test_prompt_token_count_for_priority_totals_lane_context():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", prompt_tokens=10, max_new_tokens=5),
        make_request("r1", priority=Priority.INTERACTIVE, prompt_tokens=40, max_new_tokens=10),
        make_request("r2", priority=Priority.INTERACTIVE, prompt_tokens=20, max_new_tokens=10),
    ]
    assert policy.prompt_token_count_for_priority(queue, Priority.BATCH) == 10
    assert policy.prompt_token_count_for_priority(queue, Priority.INTERACTIVE) == 60
    assert policy.prompt_token_count_for_priority([], Priority.BATCH) == 0


def test_completion_token_count_for_priority_totals_lane_decode():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", prompt_tokens=10, max_new_tokens=5),
        make_request("r1", priority=Priority.INTERACTIVE, prompt_tokens=40, max_new_tokens=10),
        make_request("r2", priority=Priority.INTERACTIVE, prompt_tokens=20, max_new_tokens=10),
    ]
    assert policy.completion_token_count_for_priority(queue, Priority.BATCH) == 5
    assert policy.completion_token_count_for_priority(queue, Priority.INTERACTIVE) == 20
    assert policy.completion_token_count_for_priority([], Priority.BATCH) == 0


def test_average_prompt_tokens_for_priority_averages_lane_context():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", prompt_tokens=10, max_new_tokens=5),
        make_request("r1", priority=Priority.INTERACTIVE, prompt_tokens=40, max_new_tokens=10),
        make_request("r2", priority=Priority.INTERACTIVE, prompt_tokens=20, max_new_tokens=10),
    ]
    assert policy.average_prompt_tokens_for_priority(queue, Priority.BATCH) == 10.0
    assert policy.average_prompt_tokens_for_priority(queue, Priority.INTERACTIVE) == 30.0
    assert policy.average_prompt_tokens_for_priority([], Priority.BATCH) == 0.0


def test_average_completion_tokens_for_priority_averages_lane_decode():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", prompt_tokens=10, max_new_tokens=5),
        make_request("r1", priority=Priority.INTERACTIVE, prompt_tokens=40, max_new_tokens=10),
        make_request("r2", priority=Priority.INTERACTIVE, prompt_tokens=20, max_new_tokens=20),
    ]
    assert policy.average_completion_tokens_for_priority(queue, Priority.BATCH) == 5.0
    assert policy.average_completion_tokens_for_priority(queue, Priority.INTERACTIVE) == 15.0
    assert policy.average_completion_tokens_for_priority([], Priority.BATCH) == 0.0



def test_median_prompt_tokens_for_priority_medians_lane_context():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", prompt_tokens=10, max_new_tokens=5),
        make_request("r1", priority=Priority.INTERACTIVE, prompt_tokens=40, max_new_tokens=10),
        make_request("r2", priority=Priority.INTERACTIVE, prompt_tokens=20, max_new_tokens=10),
        make_request("r3", priority=Priority.INTERACTIVE, prompt_tokens=100, max_new_tokens=10),
    ]
    assert policy.median_prompt_tokens_for_priority(queue, Priority.BATCH) == 10.0
    assert policy.median_prompt_tokens_for_priority(queue, Priority.INTERACTIVE) == 40.0
    assert policy.median_prompt_tokens_for_priority([], Priority.BATCH) == 0.0


def test_median_prompt_tokens_for_priority_averages_even_lane():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", priority=Priority.INTERACTIVE, prompt_tokens=20, max_new_tokens=10),
        make_request("r1", priority=Priority.INTERACTIVE, prompt_tokens=40, max_new_tokens=10),
    ]
    assert policy.median_prompt_tokens_for_priority(queue, Priority.INTERACTIVE) == 30.0


def test_median_completion_tokens_for_priority_medians_lane_decode():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", prompt_tokens=10, max_new_tokens=5),
        make_request("r1", priority=Priority.INTERACTIVE, prompt_tokens=40, max_new_tokens=10),
        make_request("r2", priority=Priority.INTERACTIVE, prompt_tokens=20, max_new_tokens=20),
        make_request("r3", priority=Priority.INTERACTIVE, prompt_tokens=100, max_new_tokens=100),
    ]
    assert policy.median_completion_tokens_for_priority(queue, Priority.BATCH) == 5.0
    assert policy.median_completion_tokens_for_priority(queue, Priority.INTERACTIVE) == 20.0
    assert policy.median_completion_tokens_for_priority([], Priority.BATCH) == 0.0


def test_median_completion_tokens_for_priority_averages_even_lane():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", priority=Priority.INTERACTIVE, prompt_tokens=20, max_new_tokens=10),
        make_request("r1", priority=Priority.INTERACTIVE, prompt_tokens=40, max_new_tokens=30),
    ]
    assert policy.median_completion_tokens_for_priority(queue, Priority.INTERACTIVE) == 20.0


def test_token_cost_range_for_priority_spreads_lane_costs():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", prompt_tokens=10, max_new_tokens=5),
        make_request("r1", priority=Priority.INTERACTIVE, prompt_tokens=40, max_new_tokens=10),
        make_request("r2", priority=Priority.INTERACTIVE, prompt_tokens=20, max_new_tokens=20),
    ]
    assert policy.token_cost_range_for_priority(queue, Priority.BATCH) == 0
    assert policy.token_cost_range_for_priority(queue, Priority.INTERACTIVE) == 10
    assert policy.token_cost_range_for_priority([], Priority.BATCH) == 0


def test_prompt_token_range_for_priority_spreads_lane_prompts():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", prompt_tokens=10, max_new_tokens=5),
        make_request("r1", priority=Priority.INTERACTIVE, prompt_tokens=40, max_new_tokens=10),
        make_request("r2", priority=Priority.INTERACTIVE, prompt_tokens=20, max_new_tokens=20),
    ]
    assert policy.prompt_token_range_for_priority(queue, Priority.BATCH) == 0
    assert policy.prompt_token_range_for_priority(queue, Priority.INTERACTIVE) == 20
    assert policy.prompt_token_range_for_priority([], Priority.BATCH) == 0


def test_completion_token_range_for_priority_spreads_lane_completions():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", prompt_tokens=10, max_new_tokens=5),
        make_request("r1", priority=Priority.INTERACTIVE, prompt_tokens=40, max_new_tokens=10),
        make_request("r2", priority=Priority.INTERACTIVE, prompt_tokens=20, max_new_tokens=20),
    ]
    assert policy.completion_token_range_for_priority(queue, Priority.BATCH) == 0
    assert policy.completion_token_range_for_priority(queue, Priority.INTERACTIVE) == 10
    assert policy.completion_token_range_for_priority([], Priority.BATCH) == 0


def test_total_token_average_for_priority_averages_lane_costs():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", prompt_tokens=10, max_new_tokens=5),
        make_request("r1", priority=Priority.INTERACTIVE, prompt_tokens=40, max_new_tokens=10),
        make_request("r2", priority=Priority.INTERACTIVE, prompt_tokens=20, max_new_tokens=20),
    ]
    assert policy.total_token_average_for_priority(queue, Priority.BATCH) == 15.0
    assert policy.total_token_average_for_priority(queue, Priority.INTERACTIVE) == 45.0
    assert policy.total_token_average_for_priority([], Priority.BATCH) == 0.0


def test_total_tokens_for_priority_sums_lane_costs():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", prompt_tokens=10, max_new_tokens=5),
        make_request("r1", priority=Priority.INTERACTIVE, prompt_tokens=40, max_new_tokens=10),
        make_request("r2", priority=Priority.INTERACTIVE, prompt_tokens=20, max_new_tokens=20),
    ]
    assert policy.total_tokens_for_priority(queue, Priority.BATCH) == 15
    assert policy.total_tokens_for_priority(queue, Priority.INTERACTIVE) == 90
    assert policy.total_tokens_for_priority([], Priority.BATCH) == 0


def test_min_total_tokens_for_priority_finds_lane_floor():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", prompt_tokens=10, max_new_tokens=5),
        make_request("r1", priority=Priority.INTERACTIVE, prompt_tokens=40, max_new_tokens=10),
        make_request("r2", priority=Priority.INTERACTIVE, prompt_tokens=20, max_new_tokens=20),
    ]
    assert policy.min_total_tokens_for_priority(queue, Priority.BATCH) == 15
    assert policy.min_total_tokens_for_priority(queue, Priority.INTERACTIVE) == 40
    assert policy.min_total_tokens_for_priority([], Priority.BATCH) == 0


def test_max_total_tokens_for_priority_finds_lane_ceiling():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", prompt_tokens=10, max_new_tokens=5),
        make_request("r1", priority=Priority.INTERACTIVE, prompt_tokens=40, max_new_tokens=10),
        make_request("r2", priority=Priority.INTERACTIVE, prompt_tokens=20, max_new_tokens=20),
    ]
    assert policy.max_total_tokens_for_priority(queue, Priority.BATCH) == 15
    assert policy.max_total_tokens_for_priority(queue, Priority.INTERACTIVE) == 50
    assert policy.max_total_tokens_for_priority([], Priority.BATCH) == 0

def test_median_total_tokens_for_priority_medians_lane_costs():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", prompt_tokens=10, max_new_tokens=5),
        make_request("r1", priority=Priority.INTERACTIVE, prompt_tokens=40, max_new_tokens=10),
        make_request("r2", priority=Priority.INTERACTIVE, prompt_tokens=20, max_new_tokens=20),
        make_request("r3", priority=Priority.INTERACTIVE, prompt_tokens=100, max_new_tokens=100),
    ]
    assert policy.median_total_tokens_for_priority(queue, Priority.BATCH) == 15.0
    assert policy.median_total_tokens_for_priority(queue, Priority.INTERACTIVE) == 50.0
    assert policy.median_total_tokens_for_priority([], Priority.BATCH) == 0.0


def test_median_total_tokens_for_priority_averages_even_lane():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", priority=Priority.INTERACTIVE, prompt_tokens=20, max_new_tokens=10),
        make_request("r1", priority=Priority.INTERACTIVE, prompt_tokens=40, max_new_tokens=30),
    ]
    assert policy.median_total_tokens_for_priority(queue, Priority.INTERACTIVE) == 50.0



def test_total_token_range_for_priority_measures_lane_spread():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", prompt_tokens=10, max_new_tokens=5),
        make_request("r1", priority=Priority.INTERACTIVE, prompt_tokens=40, max_new_tokens=10),
        make_request("r2", priority=Priority.INTERACTIVE, prompt_tokens=20, max_new_tokens=20),
        make_request("r3", priority=Priority.INTERACTIVE, prompt_tokens=100, max_new_tokens=100),
    ]
    assert policy.total_token_range_for_priority(queue, Priority.BATCH) == 0
    assert policy.total_token_range_for_priority(queue, Priority.INTERACTIVE) == 160
    assert policy.total_token_range_for_priority([], Priority.BATCH) == 0


def test_token_cost_stddev_for_priority_measures_lane_spread():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", prompt_tokens=10, max_new_tokens=5),
        make_request("r1", priority=Priority.INTERACTIVE, prompt_tokens=40, max_new_tokens=10),
        make_request("r2", priority=Priority.INTERACTIVE, prompt_tokens=20, max_new_tokens=20),
    ]
    assert policy.token_cost_stddev_for_priority(queue, Priority.BATCH) == 0.0
    assert policy.token_cost_stddev_for_priority(queue, Priority.INTERACTIVE) == 5.0
    assert policy.token_cost_stddev_for_priority([], Priority.BATCH) == 0.0


def test_token_cost_variance_for_priority_measures_lane_spread():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", prompt_tokens=10, max_new_tokens=5),
        make_request("r1", priority=Priority.INTERACTIVE, prompt_tokens=40, max_new_tokens=10),
        make_request("r2", priority=Priority.INTERACTIVE, prompt_tokens=20, max_new_tokens=20),
    ]
    assert policy.token_cost_variance_for_priority(queue, Priority.BATCH) == 0.0
    assert policy.token_cost_variance_for_priority(queue, Priority.INTERACTIVE) == 25.0
    assert policy.token_cost_variance_for_priority([], Priority.BATCH) == 0.0


def test_token_cost_variance_measures_whole_queue_spread():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", prompt_tokens=10, max_new_tokens=5),
        make_request("r1", priority=Priority.INTERACTIVE, prompt_tokens=40, max_new_tokens=10),
        make_request("r2", priority=Priority.INTERACTIVE, prompt_tokens=20, max_new_tokens=20),
    ]
    assert policy.token_cost_variance(queue) == 650.0 / 3.0
    assert policy.token_cost_variance(queue[:1]) == 0.0
    assert policy.token_cost_variance([]) == 0.0


def test_token_cost_stddev_measures_whole_queue_spread():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", prompt_tokens=10, max_new_tokens=5),
        make_request("r1", priority=Priority.INTERACTIVE, prompt_tokens=40, max_new_tokens=10),
        make_request("r2", priority=Priority.INTERACTIVE, prompt_tokens=20, max_new_tokens=20),
    ]
    assert policy.token_cost_stddev(queue) == (650.0 / 3.0) ** 0.5
    assert policy.token_cost_stddev(queue[:1]) == 0.0
    assert policy.token_cost_stddev([]) == 0.0


def test_prompt_token_variance_measures_prompt_size_spread():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", prompt_tokens=10, max_new_tokens=5),
        make_request("r1", priority=Priority.INTERACTIVE, prompt_tokens=40, max_new_tokens=10),
        make_request("r2", priority=Priority.INTERACTIVE, prompt_tokens=20, max_new_tokens=20),
    ]
    assert policy.prompt_token_variance(queue) == pytest.approx(1400.0 / 9.0)
    assert policy.prompt_token_variance(queue[:1]) == 0.0
    assert policy.prompt_token_variance([]) == 0.0


def test_prompt_token_stddev_measures_prompt_spread_in_tokens():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", prompt_tokens=10, max_new_tokens=5),
        make_request("r1", priority=Priority.INTERACTIVE, prompt_tokens=40, max_new_tokens=10),
        make_request("r2", priority=Priority.INTERACTIVE, prompt_tokens=20, max_new_tokens=20),
    ]
    assert policy.prompt_token_stddev(queue) == pytest.approx((1400.0 / 9.0) ** 0.5)
    assert policy.prompt_token_stddev(queue[:1]) == 0.0
    assert policy.prompt_token_stddev([]) == 0.0


def test_completion_token_variance_measures_completion_spread():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", prompt_tokens=10, max_new_tokens=5),
        make_request("r1", priority=Priority.INTERACTIVE, prompt_tokens=40, max_new_tokens=10),
        make_request("r2", priority=Priority.INTERACTIVE, prompt_tokens=20, max_new_tokens=20),
    ]
    assert policy.completion_token_variance(queue) == pytest.approx(350.0 / 9.0)
    assert policy.completion_token_variance(queue[:1]) == 0.0
    assert policy.completion_token_variance([]) == 0.0


def test_completion_token_stddev_measures_completion_spread_in_tokens():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", prompt_tokens=10, max_new_tokens=5),
        make_request("r1", priority=Priority.INTERACTIVE, prompt_tokens=40, max_new_tokens=10),
        make_request("r2", priority=Priority.INTERACTIVE, prompt_tokens=20, max_new_tokens=20),
    ]
    assert policy.completion_token_stddev(queue) == pytest.approx((350.0 / 9.0) ** 0.5)
    assert policy.completion_token_stddev(queue[:1]) == 0.0
    assert policy.completion_token_stddev([]) == 0.0


def test_total_token_variance_measures_total_cost_spread():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", prompt_tokens=10, max_new_tokens=5),
        make_request("r1", priority=Priority.INTERACTIVE, prompt_tokens=40, max_new_tokens=10),
        make_request("r2", priority=Priority.INTERACTIVE, prompt_tokens=20, max_new_tokens=20),
    ]
    # totals are 15, 50, 40; mean 35; squared gaps 400, 225, 25
    assert policy.total_token_variance(queue) == pytest.approx(650.0 / 3.0)
    assert policy.total_token_variance(queue[:1]) == 0.0
    assert policy.total_token_variance([]) == 0.0


def test_total_token_stddev_measures_total_cost_spread_in_tokens():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", prompt_tokens=10, max_new_tokens=5),
        make_request("r1", priority=Priority.INTERACTIVE, prompt_tokens=40, max_new_tokens=10),
        make_request("r2", priority=Priority.INTERACTIVE, prompt_tokens=20, max_new_tokens=20),
    ]
    assert policy.total_token_stddev(queue) == pytest.approx((650.0 / 3.0) ** 0.5)
    assert policy.total_token_stddev(queue[:1]) == 0.0
    assert policy.total_token_stddev([]) == 0.0


def test_total_token_mean_absolute_deviation_measures_typical_gap():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", prompt_tokens=10, max_new_tokens=5),
        make_request("r1", priority=Priority.INTERACTIVE, prompt_tokens=40, max_new_tokens=10),
        make_request("r2", priority=Priority.INTERACTIVE, prompt_tokens=20, max_new_tokens=20),
    ]
    # totals are 15, 50, 40; mean 35; gaps 20, 15, 5
    assert policy.total_token_mean_absolute_deviation(queue) == pytest.approx(40.0 / 3.0)
    assert policy.total_token_mean_absolute_deviation(queue[:1]) == 0.0
    assert policy.total_token_mean_absolute_deviation([]) == 0.0


def test_total_token_coefficient_of_variation_scales_spread_by_mean():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", prompt_tokens=10, max_new_tokens=5),
        make_request("r1", priority=Priority.INTERACTIVE, prompt_tokens=40, max_new_tokens=10),
        make_request("r2", priority=Priority.INTERACTIVE, prompt_tokens=20, max_new_tokens=20),
    ]
    assert policy.total_token_coefficient_of_variation(queue) == pytest.approx((650.0 / 3.0) ** 0.5 / 35.0)
    assert policy.total_token_coefficient_of_variation(queue[:1]) == 0.0
    assert policy.total_token_coefficient_of_variation([]) == 0.0


def test_total_token_median_absolute_deviation_measures_typical_gap_steadily():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", prompt_tokens=10, max_new_tokens=5),
        make_request("r1", priority=Priority.INTERACTIVE, prompt_tokens=40, max_new_tokens=10),
        make_request("r2", priority=Priority.INTERACTIVE, prompt_tokens=20, max_new_tokens=20),
    ]
    # totals are 15, 50, 40; median 40; gaps 25, 10, 0; median gap 10
    assert policy.total_token_median_absolute_deviation(queue) == pytest.approx(10.0)
    assert policy.total_token_median_absolute_deviation(queue[:1]) == 0.0
    assert policy.total_token_median_absolute_deviation([]) == 0.0


def test_total_token_interquartile_range_measures_middle_spread():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", prompt_tokens=10, max_new_tokens=5),
        make_request("r1", priority=Priority.INTERACTIVE, prompt_tokens=40, max_new_tokens=10),
        make_request("r2", priority=Priority.INTERACTIVE, prompt_tokens=20, max_new_tokens=20),
    ]
    # totals are 15, 50, 40; quartiles 27.5 and 45.0
    assert policy.total_token_interquartile_range(queue) == pytest.approx(17.5)
    assert policy.total_token_interquartile_range(queue[:1]) == 0.0
    assert policy.total_token_interquartile_range([]) == 0.0


def test_total_token_midhinge_averages_the_quartiles():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", prompt_tokens=10, max_new_tokens=5),
        make_request("r1", priority=Priority.INTERACTIVE, prompt_tokens=40, max_new_tokens=10),
        make_request("r2", priority=Priority.INTERACTIVE, prompt_tokens=20, max_new_tokens=20),
    ]
    # totals are 15, 50, 40; quartiles 27.5 and 45.0; mean 36.25
    assert policy.total_token_midhinge(queue) == pytest.approx(36.25)
    assert policy.total_token_midhinge(queue[:1]) == 0.0
    assert policy.total_token_midhinge([]) == 0.0


def test_total_token_trimean_weights_the_median():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", prompt_tokens=10, max_new_tokens=5),
        make_request("r1", priority=Priority.INTERACTIVE, prompt_tokens=40, max_new_tokens=10),
        make_request("r2", priority=Priority.INTERACTIVE, prompt_tokens=20, max_new_tokens=20),
    ]
    # totals are 15, 50, 40; quartiles 27.5 and 45.0, median 40
    assert policy.total_token_trimean(queue) == pytest.approx(38.125)
    assert policy.total_token_trimean(queue[:1]) == 0.0
    assert policy.total_token_trimean([]) == 0.0


def test_total_token_quartile_skewness_reads_asymmetry():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", prompt_tokens=10, max_new_tokens=5),
        make_request("r1", priority=Priority.INTERACTIVE, prompt_tokens=40, max_new_tokens=10),
        make_request("r2", priority=Priority.INTERACTIVE, prompt_tokens=20, max_new_tokens=20),
    ]
    # totals are 15, 50, 40; quartiles 27.5 and 45.0, median 40
    assert policy.total_token_quartile_skewness(queue) == pytest.approx(-3.0 / 7.0)
    assert policy.total_token_quartile_skewness(queue[:1]) == 0.0
    assert policy.total_token_quartile_skewness([]) == 0.0


def test_total_token_quartile_deviation_halves_the_spread():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", prompt_tokens=10, max_new_tokens=5),
        make_request("r1", priority=Priority.INTERACTIVE, prompt_tokens=40, max_new_tokens=10),
        make_request("r2", priority=Priority.INTERACTIVE, prompt_tokens=20, max_new_tokens=20),
    ]
    # totals are 15, 50, 40; quartiles 27.5 and 45.0; half spread 8.75
    assert policy.total_token_quartile_deviation(queue) == pytest.approx(8.75)
    assert policy.total_token_quartile_deviation(queue[:1]) == 0.0
    assert policy.total_token_quartile_deviation([]) == 0.0


def test_total_token_interquartile_mean_averages_middle_half():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", prompt_tokens=10, max_new_tokens=5),
        make_request("r1", priority=Priority.INTERACTIVE, prompt_tokens=40, max_new_tokens=10),
        make_request("r2", priority=Priority.INTERACTIVE, prompt_tokens=20, max_new_tokens=20),
    ]
    # totals are 15, 50, 40; quartiles 27.5 and 45.0; only 40 is in range
    assert policy.total_token_interquartile_mean(queue) == pytest.approx(40.0)
    assert policy.total_token_interquartile_mean(queue[:1]) == 0.0
    assert policy.total_token_interquartile_mean([]) == 0.0


def test_largest_request_share_flags_a_dominant_request():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", prompt_tokens=10, max_new_tokens=5),
        make_request("r1", priority=Priority.INTERACTIVE, prompt_tokens=40, max_new_tokens=10),
        make_request("r2", priority=Priority.INTERACTIVE, prompt_tokens=20, max_new_tokens=20),
    ]
    # totals are 15, 50, 40; largest is 50 of 105
    assert policy.largest_request_share(queue) == pytest.approx(50 / 105)
    assert policy.largest_request_share(queue[:1]) == pytest.approx(1.0)
    assert policy.largest_request_share([]) == 0.0


def test_smallest_request_share_measures_the_cheapest_request():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", prompt_tokens=10, max_new_tokens=5),
        make_request("r1", priority=Priority.INTERACTIVE, prompt_tokens=40, max_new_tokens=10),
        make_request("r2", priority=Priority.INTERACTIVE, prompt_tokens=20, max_new_tokens=20),
    ]
    # totals are 15, 50, 40; smallest is 15 of 105
    assert policy.smallest_request_share(queue) == pytest.approx(15 / 105)
    assert policy.smallest_request_share(queue[:1]) == pytest.approx(1.0)
    assert policy.smallest_request_share([]) == 0.0


def test_request_share_range_spans_largest_to_smallest():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", prompt_tokens=10, max_new_tokens=5),
        make_request("r1", priority=Priority.INTERACTIVE, prompt_tokens=40, max_new_tokens=10),
        make_request("r2", priority=Priority.INTERACTIVE, prompt_tokens=20, max_new_tokens=20),
    ]
    # totals are 15, 50, 40; shares run from 15/105 up to 50/105
    assert policy.request_share_range(queue) == pytest.approx(50 / 105 - 15 / 105)
    assert policy.request_share_range(queue[:1]) == 0.0
    assert policy.request_share_range([]) == 0.0


def test_median_request_share_reads_the_typical_request():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", prompt_tokens=10, max_new_tokens=5),
        make_request("r1", priority=Priority.INTERACTIVE, prompt_tokens=40, max_new_tokens=10),
        make_request("r2", priority=Priority.INTERACTIVE, prompt_tokens=20, max_new_tokens=20),
    ]
    # totals are 15, 50, 40; shares are 15/105, 50/105, 40/105; median is 40/105
    assert policy.median_request_share(queue) == pytest.approx(40 / 105)
    assert policy.median_request_share(queue[:1]) == pytest.approx(1.0)
    assert policy.median_request_share([]) == 0.0


def test_mean_request_share_averages_each_request_slice():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", prompt_tokens=10, max_new_tokens=5),
        make_request("r1", priority=Priority.INTERACTIVE, prompt_tokens=40, max_new_tokens=10),
        make_request("r2", priority=Priority.INTERACTIVE, prompt_tokens=20, max_new_tokens=20),
    ]
    # shares are 15/105, 50/105, 40/105; their mean is 1/3
    assert policy.mean_request_share(queue) == pytest.approx(1 / 3)
    assert policy.mean_request_share(queue[:1]) == pytest.approx(1.0)
    assert policy.mean_request_share([]) == 0.0


def test_request_share_stddev_spreads_around_the_mean_share():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", prompt_tokens=10, max_new_tokens=5),
        make_request("r1", priority=Priority.INTERACTIVE, prompt_tokens=40, max_new_tokens=10),
        make_request("r2", priority=Priority.INTERACTIVE, prompt_tokens=20, max_new_tokens=20),
    ]
    # shares are 15/105, 50/105, 40/105; pstdev of those three shares
    shares = [15 / 105, 50 / 105, 40 / 105]
    mean = sum(shares) / 3
    expected = (sum((x - mean) ** 2 for x in shares) / 3) ** 0.5
    assert policy.request_share_stddev(queue) == pytest.approx(expected)
    # evenly sized requests have no spread
    even = [
        make_request("e0", prompt_tokens=10, max_new_tokens=10),
        make_request("e1", prompt_tokens=10, max_new_tokens=10),
    ]
    assert policy.request_share_stddev(even) == pytest.approx(0.0)
    assert policy.request_share_stddev(queue[:1]) == 0.0
    assert policy.request_share_stddev([]) == 0.0



def test_request_share_variance_squares_the_share_spread():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", prompt_tokens=10, max_new_tokens=5),
        make_request("r1", priority=Priority.INTERACTIVE, prompt_tokens=40, max_new_tokens=10),
        make_request("r2", priority=Priority.INTERACTIVE, prompt_tokens=20, max_new_tokens=20),
    ]
    # shares are 15/105, 50/105, 40/105; variance is the stddev squared
    assert policy.request_share_variance(queue) == pytest.approx(
        policy.request_share_stddev(queue) ** 2
    )
    even = [
        make_request("e0", prompt_tokens=10, max_new_tokens=10),
        make_request("e1", prompt_tokens=10, max_new_tokens=10),
    ]
    assert policy.request_share_variance(even) == pytest.approx(0.0)
    assert policy.request_share_variance(queue[:1]) == 0.0
    assert policy.request_share_variance([]) == 0.0


def test_request_share_median_absolute_deviation_is_robust_spread():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", prompt_tokens=10, max_new_tokens=5),
        make_request("r1", priority=Priority.INTERACTIVE, prompt_tokens=40, max_new_tokens=10),
        make_request("r2", priority=Priority.INTERACTIVE, prompt_tokens=20, max_new_tokens=20),
    ]
    # shares are 15/105, 50/105, 40/105; median share is 40/105 and the
    # median absolute deviation from it is 25/105's neighbour, 0/105.. sorted devs are 0, 10/105, 25/105 -> median 10/105
    assert policy.request_share_median_absolute_deviation(queue) == pytest.approx(10 / 105)
    even = [
        make_request("e0", prompt_tokens=10, max_new_tokens=10),
        make_request("e1", prompt_tokens=10, max_new_tokens=10),
    ]
    assert policy.request_share_median_absolute_deviation(even) == pytest.approx(0.0)
    assert policy.request_share_median_absolute_deviation(queue[:1]) == 0.0
    assert policy.request_share_median_absolute_deviation([]) == 0.0

def test_request_share_mean_absolute_deviation_is_typical_gap():
    policy = BatchingPolicy()
    queue = [
        make_request("r0", prompt_tokens=10, max_new_tokens=5),
        make_request("r1", priority=Priority.INTERACTIVE, prompt_tokens=40, max_new_tokens=10),
        make_request("r2", priority=Priority.INTERACTIVE, prompt_tokens=20, max_new_tokens=20),
    ]
    # shares are 15/105, 50/105, 40/105; mean share is 35/105 and the
    # mean absolute deviation from it is (20+15+5)/105/3 = 8/63
    assert policy.request_share_mean_absolute_deviation(queue) == pytest.approx(8 / 63)
    even = [
        make_request("e0", prompt_tokens=10, max_new_tokens=10),
        make_request("e1", prompt_tokens=10, max_new_tokens=10),
    ]
    assert policy.request_share_mean_absolute_deviation(even) == pytest.approx(0.0)
    assert policy.request_share_mean_absolute_deviation(queue[:1]) == 0.0
    assert policy.request_share_mean_absolute_deviation([]) == 0.0
