"""Read a TMInterface .inputs file back into per-step action indices (the inverse of
run_to_video.write_actions_in_tmi_format). Lines look like "1.05-1.1 press right"; a key is held on [start, end)."""

from pathlib import Path

from config_files.inputs_list import inputs

KEYS = {"up": "accelerate", "down": "brake", "left": "left", "right": "right"}


def decode_inputs(path: Path, n_steps: int, step_s: float = 0.05) -> list[int]:
    spans = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        span, verb, key = line.split()
        if verb != "press" or key not in KEYS:
            raise ValueError(f"{path}: cannot read line {line!r}")
        start, end = (round(float(v) * 100) for v in span.split("-"))   # centiseconds avoid float edges
        spans.append((start, end, KEYS[key]))
    step_cs = round(step_s * 100)
    actions = []
    for k in range(n_steps):
        t = k * step_cs
        held = {name: any(a <= t < b for a, b, key in spans if key == name) for name in KEYS.values()}
        actions.append(inputs.index(held))   # raises if the file holds a key combination the agent never used
    return actions
