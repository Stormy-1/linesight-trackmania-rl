"""Export the project's real networks for the site's "Inside the networks" visualizer (site/data/nets/).

Weights go to little-endian float32 .bin files (W0, b0, W1, b1, W2, b2, row-major as PyTorch stores them); the
inputs each network actually saw go to JSON. The browser runs the forward pass itself, so the build checks here
that this numpy forward pass reproduces the logged outputs before anything is written.
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_site_data import EXPLAINER_RUN, LIVE, _centerline_xz, _read_run, _summary  # noqa: E402
from trackmania_rl.residual_observation import OBSERVATION_NAMES  # noqa: E402
from trackmania_rl.speed_features import FEATURE_NAMES, track_point_features  # noqa: E402

OUT = ROOT / "site" / "data" / "nets"
TD3_CHECKPOINT = ROOT / "eval_results" / "residual_rl" / "td3_v3" / "final.pt"
TD3_RUN = LIVE / "B07-Race_test_v9_rl_rob"      # the hero run: noisy run 1 of 10, where RL fixes B07
SPEED_CHECKPOINT = ROOT / "eval_results" / "speed_model" / "speed_model_v1.pt"
SPEED_STEP = 4                                   # every 4th 0.5 m line point = 2 m, as in explainer.json
STEER_SCALE, SPEED_SCALE_MPS = 0.25, 8.0         # residual_action.py: a in [-1, 1] -> ±0.25 steer, ±8 m/s

TD3_LABELS = {
    "lateral_error": "Off the line, sideways", "sin_heading_error": "Heading error (sin)",
    "cos_heading_error": "Heading error (cos)", "elevation_error": "Height off the line", "speed": "Speed",
    "target_speed": "Planned speed", "speed_error": "Speed vs plan", "slip_angle": "Sliding angle",
    "base_steering": "Stack's steering", "base_throttle_minus_brake": "Stack's pedal",
    "slope_0_30": "Slope, next 30 m", "slope_30_80": "Slope, 30–80 m ahead",
    "min_vertical_curvature_ahead_50": "Sharpest crest within 50 m", "in_jump": "In a jump",
    "distance_to_next_jump": "Distance to next jump", "next_jump_speed": "Next jump's speed",
    "ground_contact": "Wheels on the ground",
}
SPEED_LABELS = {
    "abs_curvature": "Bend here", "slope_-5_5": "Slope here", "slope_0_30": "Slope, next 30 m",
    "slope_30_80": "Slope, 30–80 m ahead", "vertical_curvature": "Crest or dip here",
    "min_vertical_curvature_ahead_50": "Sharpest crest within 50 m", "in_jump": "In a jump",
    "jump_speed": "Jump's take-off speed", "distance_to_next_jump": "Distance to next jump",
    "next_jump_speed": "Next jump's speed", "distance_from_start": "Distance from the start",
}


def _label(name: str, fixed: dict) -> str:
    if name in fixed:
        return fixed[name]
    if name.startswith("curvature_"):
        d = name.split("_")[1]
        return "Bend here" if d == "0" else f"Bend {d} m ahead"
    if name.startswith("target_ahead_"):
        return f"Planned speed {name.split('_')[2]} m ahead"
    if name.startswith("ray_"):
        deg = int(name[4:])
        return "Wall straight ahead" if deg == 0 else f"Wall {abs(deg)}° {'right' if deg > 0 else 'left'}"
    if name.startswith("max_abs_curvature_"):
        _, _, _, side, a, b = name.split("_")
        return f"Sharpest bend {a}–{b} m {side}"
    raise KeyError(name)


def _linear_layers(state: dict, prefix: str) -> list[np.ndarray]:
    keys = [f"{prefix}.{i}.{p}" for i in (0, 2, 4) for p in ("weight", "bias")]
    return [state[k].numpy().astype(np.float32) for k in keys]


def load_actor_params() -> list[np.ndarray]:
    return _linear_layers(torch.load(TD3_CHECKPOINT, map_location="cpu", weights_only=True)["actor"], "net")


def load_speed_params() -> dict:
    state = torch.load(SPEED_CHECKPOINT, map_location="cpu", weights_only=True)["state_dict"]
    return {"layers": _linear_layers(state, "net"), "mean": state["mean"].numpy(), "std": state["std"].numpy(),
            "target_mean": float(state["target_mean"]), "target_std": float(state["target_std"])}


def mlp_forward(params: list[np.ndarray], x: np.ndarray, out: str = "linear") -> np.ndarray:
    """Linear-ReLU-Linear-ReLU-Linear, then tanh or nothing: the same maths the browser runs."""
    w0, b0, w1, b1, w2, b2 = params
    h = np.maximum(x @ w0.T + b0, 0)
    h = np.maximum(h @ w1.T + b1, 0)
    y = h @ w2.T + b2
    return np.tanh(y) if out == "tanh" else y


def speed_forward(p: dict, feats: np.ndarray) -> np.ndarray:
    return p["target_mean"] + p["target_std"] * mlp_forward(p["layers"], (feats - p["mean"]) / p["std"])[:, 0]


def explainer_geometry():
    from trackmania_rl.hybrid_state import build_centerline_geometry
    return build_centerline_geometry(np.load(ROOT / "maps" / _summary(LIVE / EXPLAINER_RUN)["centerline"]))


def _write_bin(name: str, arrays: list[np.ndarray]) -> None:
    (OUT / name).write_bytes(b"".join(np.ascontiguousarray(a, dtype="<f4").tobytes() for a in arrays))


def _write_json(name: str, payload: dict) -> None:
    path = OUT / name
    path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {path.relative_to(ROOT)} ({path.stat().st_size // 1024} KB)")


def export_td3() -> dict:
    data = np.load(TD3_RUN / "run01_rl.npz")
    obs, active, logged = np.round(data["observations"], 6), data["residual_active"], data["actions"]   # check what ships
    params = load_actor_params()
    err = float(np.abs(mlp_forward(params, obs, out="tanh")[active] - logged[active]).max())
    assert err < 1e-4, f"numpy actor does not reproduce the logged actions (max error {err})"
    run = _read_run(TD3_RUN / "run01.csv")
    assert len(run["t"]) == len(obs), (len(run["t"]), len(obs))
    _write_bin("td3.bin", params)
    payload = {
        "layers": [obs.shape[1], 256, 256, 2], "out": "tanh", "weights": "td3.bin",
        "keys": list(OBSERVATION_NAMES), "names": [_label(n, TD3_LABELS) for n in OBSERVATION_NAMES],
        "outputs": ["Δ steering", "Δ target speed"], "out_scale": [STEER_SCALE, SPEED_SCALE_MPS],
        "obs": obs.tolist(), "active": active.astype(int).tolist(),
        "action": np.round(logged, 4).tolist(), "t": run["t"], "x": run["x"], "z": run["z"], "v": run["v"],
        "cl": _centerline_xz("B07-Race"), "max_abs_err": err,
        "time": _summary(TD3_RUN)["runs"][0]["race_time_s"],
        "source": "eval_results/residual_rl/td3_v3/final.pt (actor); "
                  "eval_results/hybrid_live/B07-Race_test_v9_rl_rob/run01_rl.npz (observations, actions)"}
    _write_json("td3.json", payload)
    return payload


def export_speed() -> dict:
    p = load_speed_params()
    geometry = explainer_geometry()
    idx = np.arange(0, len(geometry.points), SPEED_STEP)
    feats = np.round(track_point_features(geometry)[idx], 5)   # predict from exactly what the site ships
    _write_bin("speed.bin", p["layers"])
    payload = {
        "layers": [len(FEATURE_NAMES), 64, 64, 1], "out": "linear", "weights": "speed.bin",
        "keys": list(FEATURE_NAMES), "names": [_label(n, SPEED_LABELS) for n in FEATURE_NAMES],
        "outputs": ["Pro speed"], "mean": p["mean"].tolist(), "std": p["std"].tolist(),
        "target_mean": p["target_mean"], "target_std": p["target_std"],
        "s": np.round(geometry.cumulative_lengths[idx], 1).tolist(),
        "x": np.round(geometry.points[idx, 0], 1).tolist(), "z": np.round(geometry.points[idx, 2], 1).tolist(),
        "feats": feats.tolist(), "pred": np.round(speed_forward(p, feats), 3).tolist(),
        "source": "eval_results/speed_model/speed_model_v1.pt on the A05-Race official line (same as explainer.json)"}
    _write_json("speed.json", payload)
    return payload


IQN_RUN = ROOT / "eval_results" / "era1" / "hock_54_000"   # capture.npz from scripts/capture_iqn_replay.py (15 MB, local)
IQN_EVERY = 2                                               # every 2nd 50 ms step: 10 frames per second on the site
IQN_COLS = 20                                               # frames per row in the sprite sheet
IQN_ACTIONS = ["Gas", "Gas + left", "Gas + right", "Coast", "Coast + left", "Coast + right", "Brake", "Brake + left",
               "Brake + right", "Gas + brake", "Gas + brake + left", "Gas + brake + right"]


def _to_u8(a: np.ndarray) -> tuple[np.ndarray, float]:
    """Positive activations scaled so the 99th percentile is full brightness (LeakyReLU negatives show as off)."""
    top = float(np.percentile(a[a > 0], 99)) if (a > 0).any() else 1.0
    return np.clip(np.round(a / top * 255), 0, 255).astype(np.uint8), top


def _iqn_activations(frames: np.ndarray, floats: np.ndarray) -> dict:
    """Recompute the era-1 network on the captured inputs; record the camera features, float features,
    advantage-head hidden layer (mean over 32 fixed quantiles) and Q-values."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from capture_iqn_replay import load_inferer
    net = load_inferer().inference_network
    device = next(net.parameters()).device
    k = 32
    tau = torch.linspace(0.5 / k, 1 - 0.5 / k, k, device=device)
    got, out = {}, {"conv": [], "float": [], "adv": [], "q": []}
    net.img_head.register_forward_hook(lambda m, i, o: got.__setitem__("conv", o))
    net.float_feature_extractor.register_forward_hook(lambda m, i, o: got.__setitem__("float", o))
    net.A_head[1].register_forward_hook(lambda m, i, o: got.__setitem__("adv", o))
    with torch.no_grad():
        for s in range(0, len(frames), 64):
            img = (torch.from_numpy(frames[s:s + 64]).to(device, dtype=torch.float32) - 128) / 128
            fl = torch.from_numpy(floats[s:s + 64]).to(device)
            n = len(img)
            q, _ = net(img, fl, k, tau=tau.repeat_interleave(n)[:, None])   # quantile-major rows, as forward() repeats
            out["q"].append(q.reshape(k, n, -1).mean(0).cpu().numpy())
            out["adv"].append(got["adv"].reshape(k, n, -1).mean(0).cpu().numpy())
            out["conv"].append(got["conv"].reshape(n, 32, 11, 16).clamp(min=0).mean(1).cpu().numpy())
            out["float"].append(got["float"].cpu().numpy())
    return {name: np.concatenate(v) for name, v in out.items()}


def export_iqn() -> dict | None:
    if not (IQN_RUN / "capture.npz").exists():
        print("iqn: no capture.npz (run scripts/capture_iqn_replay.py); keeping the existing site/data/nets/iqn.*")
        return None
    from PIL import Image
    cap = np.load(IQN_RUN / "capture.npz")
    meta = json.loads((IQN_RUN / "capture.json").read_text())
    assert meta["gate_passed"], meta
    sha = hashlib.sha256((ROOT / meta["checkpoint"].replace("\\", "/")).read_bytes()).hexdigest()
    assert sha == meta["checkpoint_sha256"], "weights1.torch changed since the capture; re-run capture_iqn_replay.py"
    idx = np.arange(0, len(cap["actions"]), IQN_EVERY)
    frames, floats = cap["frames"][idx], cap["floats"][idx]
    act = _iqn_activations(frames, floats)
    live_top = cap["q"][idx].argmax(1)
    match = float((act["q"].argmax(1) == live_top).mean())
    assert match >= 0.9, f"offline recompute picks the live top action on only {match:.0%} of steps"
    heat, heat_top = _to_u8(act["conv"].reshape(len(idx), -1))
    fl, fl_top = _to_u8(act["float"])
    adv, adv_top = _to_u8(act["adv"])
    packed = np.concatenate([heat, fl, adv], axis=1)               # per step: 176 + 256 + 512 bytes
    (OUT / "iqn.bin").write_bytes(packed.tobytes())
    rows = -(-len(idx) // IQN_COLS)
    sheet = np.zeros((rows * 120, IQN_COLS * 160), np.uint8)
    for n, f in enumerate(frames[:, 0]):
        r, c = divmod(n, IQN_COLS)
        sheet[r * 120:(r + 1) * 120, c * 160:(c + 1) * 160] = f
    Image.fromarray(sheet).save(OUT / "iqn_frames.jpg", quality=62, optimize=True, progressive=True)
    payload = {
        "steps": len(idx), "dt": 0.05 * IQN_EVERY, "cols": IQN_COLS, "frame": [160, 120], "heat": [16, 11],
        "sizes": [heat.shape[1], fl.shape[1], adv.shape[1]], "scale": [heat_top, fl_top, adv_top],
        "actions": IQN_ACTIONS, "action": cap["actions"][idx].tolist(), "q": np.round(cap["q"][idx], 3).tolist(),
        "time_ms": meta["race_time_ms"], "agreement": meta["top_choice_agreement"], "recompute_match": match,
        "source": "save/hocko_v1/weights1.torch (10.64M frames, 6.58M parameters) replaying "
                  "eval_results/era1/hock_54_000/hock_54_000.inputs (scripts/capture_iqn_replay.py)"}
    _write_json("iqn.json", payload)
    print(f"wrote site/data/nets/iqn.bin and iqn_frames.jpg ({(OUT / 'iqn_frames.jpg').stat().st_size // 1024} KB)")
    return payload


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    td3 = export_td3()
    print(f"td3: {len(td3['t'])} steps, {sum(td3['active'])} with the residual active, max error {td3['max_abs_err']:.2e}")
    speed = export_speed()
    print(f"speed: {len(speed['s'])} line points")
    iqn = export_iqn()
    if iqn:
        print(f"iqn: {iqn['steps']} steps; offline recompute picks the live top action on {iqn['recompute_match']:.1%}")


if __name__ == "__main__":
    main()
