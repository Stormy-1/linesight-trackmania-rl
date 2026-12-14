"""The site's network visualizer must run the real networks: these pin its exports to the PyTorch models."""

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_site_networks as nets  # noqa: E402
from trackmania_rl.residual_td3 import Actor  # noqa: E402
from trackmania_rl.speed_features import track_point_features  # noqa: E402
from trackmania_rl.speed_model import load_speed_model  # noqa: E402

RUN_NPZ = ROOT / "eval_results" / "hybrid_live" / "B07-Race_test_v9_rl_rob" / "run01_rl.npz"


def test_actor_forward_matches_torch():
    params = nets.load_actor_params()
    obs = np.load(RUN_NPZ)["observations"]
    actor = Actor()
    actor.load_state_dict(torch.load(nets.TD3_CHECKPOINT, map_location="cpu", weights_only=True)["actor"])
    with torch.no_grad():
        expected = actor(torch.as_tensor(obs)).numpy()
    assert np.abs(nets.mlp_forward(params, obs, out="tanh") - expected).max() < 1e-5


def test_td3_export_reproduces_logged_actions():
    data = np.load(RUN_NPZ)
    active = data["residual_active"]
    got = nets.mlp_forward(nets.load_actor_params(), data["observations"], out="tanh")
    assert active.sum() > 100
    assert np.abs(got[active] - data["actions"][active]).max() < 1e-4


def test_speed_export_matches_model_predict():
    model = load_speed_model(nets.SPEED_CHECKPOINT)
    feats = track_point_features(nets.explainer_geometry())[::50]
    expected = model.predict(feats)
    got = nets.speed_forward(nets.load_speed_params(), feats)
    assert np.abs(got - expected).max() < 1e-3
