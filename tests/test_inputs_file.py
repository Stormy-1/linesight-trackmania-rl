from pathlib import Path

import numpy as np
import pytest

from trackmania_rl.inputs_file import decode_inputs

RUN = Path(__file__).resolve().parents[1] / "eval_results" / "era1" / "hock_54_000"


def test_decoded_54s_run_matches_recorded_greedy_actions():
    q = np.load(RUN / "q_values.npy")
    actions = np.array(decode_inputs(RUN / "hock_54_000.inputs", len(q)))
    assert (actions == q.argmax(1)).mean() >= 0.99   # the run was greedy, so the file must give back its argmax


def test_rejects_unknown_line(tmp_path):
    bad = tmp_path / "bad.inputs"
    bad.write_text("0.0-1.0 press jump\n")
    with pytest.raises(ValueError):
        decode_inputs(bad, 5)
