"""Replay the era-1 54.00 s Hockolicious run in the game and record what the IQN network sees and thinks.

The car is driven open-loop by the run's own recorded keys (eval_results/era1/hock_54_000/hock_54_000.inputs), so
the drive is the 54.00 s run. At every step the 10.64M-frame network (save/hocko_v1/weights1.torch, saved 3 minutes
after the run) gets the same frame and features and gives its Q-values. Gate for the site: the replay finishes in
54.00 s and the network's top choice matches the replayed key on >= 80% of steps.

Writes eval_results/era1/hock_54_000/capture.npz (frames, floats, q, actions) and capture.json (gate numbers).
Everything inside the network can be recomputed offline from frames + floats + weights.
"""

import hashlib
import json
import os
import sys
from multiprocessing import Lock
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config_files import config_copy  # noqa: E402
from trackmania_rl import utilities  # noqa: E402
from trackmania_rl.agents import iqn  # noqa: E402
from trackmania_rl.inputs_file import decode_inputs  # noqa: E402
from trackmania_rl.map_loader import load_next_map_zone_centers  # noqa: E402
from trackmania_rl.tmi_interaction import game_instance_manager  # noqa: E402

RUN = ROOT / "eval_results" / "era1" / "hock_54_000"
CHECKPOINT = ROOT / "save" / "hocko_v1" / "weights1.torch"
MAP_PATH, CENTERLINE = "ESL-Hockolicious.Challenge.Gbx", "ESL-Hockolicious_0.5m_cl2.npy"
RECORDED_TIME_MS, MIN_AGREEMENT = 54_000, 0.80


def load_inferer() -> iqn.Inferer:
    net, _ = iqn.make_untrained_iqn_network(jit=False, is_inference=True)
    net.eval()
    utilities.load_model_checkpoint(net, CHECKPOINT, map_location="cuda" if torch.cuda.is_available() else "cpu",
                                    allowed_missing_keys=utilities.NON_PERSISTENT_NORMALIZATION_KEYS,
                                    allowed_unexpected_keys=utilities.NON_PERSISTENT_NORMALIZATION_KEYS)
    inferer = iqn.Inferer(net, config_copy.iqn_k, config_copy.tau_epsilon_boltzmann)
    inferer.is_explo, inferer.epsilon, inferer.epsilon_boltzmann = False, 0.0, 0.0
    return inferer


def replay(tmi, inferer, actions: list[int], zone_centers) -> tuple[dict, dict]:
    log = {"frames": [], "floats": [], "q": [], "actions": []}

    def policy(img, floats):
        k = len(log["actions"])
        q = inferer.infer_network(img, floats).mean(axis=0)
        a = actions[k] if k < len(actions) else actions[-1]   # past the recording: hold the last key (reported)
        for name, v in (("frames", img.copy()), ("floats", floats.copy()), ("q", q), ("actions", a)):
            log[name].append(v)
        return a, a == int(np.argmax(q)), float(np.max(q)), q

    _, stats = tmi.rollout(exploration_policy=policy, map_path=MAP_PATH, zone_centers=zone_centers, update_network=lambda: None)
    return log, stats


def main() -> None:
    q_recorded = np.load(RUN / "q_values.npy")
    actions = decode_inputs(RUN / "hock_54_000.inputs", len(q_recorded))
    inferer = load_inferer()
    zone_centers = load_next_map_zone_centers(CENTERLINE, ROOT)
    tmi = game_instance_manager.GameInstanceManager(
        game_spawning_lock=Lock(), running_speed=config_copy.running_speed,
        run_steps_per_action=config_copy.tm_engine_step_per_action,
        max_overall_duration_ms=config_copy.cutoff_rollout_if_race_not_finished_within_duration_ms,
        max_minirace_duration_ms=config_copy.cutoff_rollout_if_no_vcp_passed_within_duration_ms,
        tmi_port=8478)
    try:
        replay(tmi, inferer, actions, zone_centers)                  # sync run: loads the map, as evaluate_checkpoints does
        log, stats = replay(tmi, inferer, actions, zone_centers)
    finally:
        os.system("taskkill /F /IM TmForever.exe 2>nul")

    q = np.array(log["q"], dtype=np.float32)
    acts = np.array(log["actions"])
    n = min(len(acts), len(actions))
    agreement = float((q[:n].argmax(1) == np.array(actions[:n])).mean())
    race_ms = int(stats.get("race_time", 0))
    result = {
        "finished": bool(stats.get("race_finished", False)), "race_time_ms": race_ms, "recorded_time_ms": RECORDED_TIME_MS,
        "steps": len(acts), "recorded_steps": len(actions), "top_choice_agreement": agreement,
        "gate_passed": bool(stats.get("race_finished", False)) and race_ms == RECORDED_TIME_MS and agreement >= MIN_AGREEMENT,
        "checkpoint": str(CHECKPOINT.relative_to(ROOT)),
        "checkpoint_sha256": hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest(),
    }
    np.savez_compressed(RUN / "capture.npz", frames=np.array(log["frames"], dtype=np.uint8),
                        floats=np.array(log["floats"], dtype=np.float32), q=q, actions=acts)
    (RUN / "capture.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
