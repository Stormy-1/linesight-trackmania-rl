"""The live runner's run summary labels how each run ended."""

import importlib.util
from pathlib import Path

import pytest

from trackmania_rl.residual_reward import STUCK, STUCK_TERMINATIONS

RUNNER = Path(__file__).resolve().parents[1] / "scripts" / "run_hybrid_controller_live.py"


@pytest.fixture(scope="module")
def summarize_run():
    spec = importlib.util.spec_from_file_location("run_hybrid_controller_live", RUNNER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.summarize_run


def summary(summarize_run, race_time_ms, finished=False, crashed=False):
    stats = {"race_finished": finished, "race_time": race_time_ms, "race_time_for_ratio": race_time_ms}
    return summarize_run({"furthest_zone_idx": 50, "actions": [0] * 10}, stats, 100, crashed, max_race_s=120.0)


def test_early_end_is_a_stuck_cutoff_the_reward_recognises(summarize_run):
    run = summary(summarize_run, 30_000)
    assert run["termination"] == STUCK
    assert run["termination"] in STUCK_TERMINATIONS
    assert run["completion_pct"] == 50.0


def test_end_near_the_race_limit_is_a_timeout(summarize_run):
    assert summary(summarize_run, 115_000)["termination"] == "Timeout_120s"


def test_finish_and_disruption_labels(summarize_run):
    assert summary(summarize_run, 40_000, finished=True)["termination"] == "Finished"
    assert summary(summarize_run, 40_000, crashed=True)["termination"] == "TMI_Disrupt"
