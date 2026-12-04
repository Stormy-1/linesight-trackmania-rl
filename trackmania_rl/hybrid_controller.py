"""The live controller: pure-pursuit steering and speed tracking on a :class:`TrackSpeedProfile`.

It has no TrackMania or RL dependencies. It reads the track-relative state from
:mod:`trackmania_rl.hybrid_state` and emits a bounded :class:`ControllerCommand`, which
:class:`trackmania_rl.hybrid_live.DiscreteActionAdapter` turns into key presses. The older
offline controllers it replaced are in :mod:`trackmania_rl.experiments.baseline_controllers`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from trackmania_rl.hybrid_state import (
    CenterlineGeometry,
    TrackRelativeState,
    recovery_required,
    sample_centerline_lookahead,
)


def _clamp(value: float, lower: float, upper: float) -> float:
    return float(np.clip(value, lower, upper))


@dataclass(frozen=True)
class ControllerCommand:
    """Bounded abstract action plus diagnostics for later adapters."""

    steering: float
    throttle: float
    brake: float
    target_speed_mps: float
    recovery: bool



@dataclass(frozen=True)
class PurePursuitControllerConfig:
    """Live-tuned controller (2026-11-10), built from the first live failures.

    * Steering aims from the car's actual position (pure pursuit), so a large
      drift gets a proportionally large correction.  The older controllers aim
      from the nearest centerline point and correct drift only via a weak
      lateral gain.
    * Target speed comes from a per-map :class:`TrackSpeedProfile` (smoothed
      corners, braking preview, jump floors).
    * Recovery keeps the car moving.  Zero-throttle recovery stopped the car
      dead on A03, A05, A07 and Hockolicious.
    """

    lookahead_m: float = 10.0
    lookahead_time_s: float = 0.45
    steering_gain: float = 2.2
    speed_preview_m: float = 5.0
    throttle_speed_gain: float = 0.25
    brake_overspeed_mps: float = 3.0
    recovery_lateral_limit_m: float = 10.0
    recovery_heading_limit_rad: float = math.radians(55.0)
    recovery_lookahead_m: float = 6.0
    recovery_target_speed_mps: float = 15.0
    recovery_min_speed_mps: float = 8.0
    # Steering authority shrinks with speed: sustained full lock at ~50 m/s
    # started a 0.9 rad ground slide on A01 (v2, 480 m).  Full authority up
    # to the start speed, then linear down to the limit at the end speed.
    steer_limit_start_mps: float = 35.0
    steer_limit_end_mps: float = 60.0
    high_speed_steer_limit: float = 0.5

    def steering_limit(self, speed_mps: float) -> float:
        span = max(self.steer_limit_end_mps - self.steer_limit_start_mps, 1e-6)
        fraction = _clamp((speed_mps - self.steer_limit_start_mps) / span, 0.0, 1.0)
        return 1.0 - fraction * (1.0 - self.high_speed_steer_limit)


class PurePursuitController:
    """Pure-pursuit steering + profile speed tracking + moving recovery."""

    def __init__(self, profile, config: PurePursuitControllerConfig | None = None):
        self.profile = profile
        self.config = config or PurePursuitControllerConfig()

    @staticmethod
    def car_xz(state: TrackRelativeState) -> np.ndarray:
        # lateral_error = t_z*off_x - t_x*off_z, so the horizontal offset is lateral * (t_z, -t_x)
        tangent = np.array([state.tangent[0], state.tangent[2]])
        tangent /= max(np.linalg.norm(tangent), 1e-9)
        normal = np.array([tangent[1], -tangent[0]])
        return np.array([state.projection[0], state.projection[2]]) + state.lateral_error_m * normal

    def command(
        self, state: TrackRelativeState, geometry: CenterlineGeometry, target_speed_offset_mps: float = 0.0
    ) -> ControllerCommand:
        """``target_speed_offset_mps`` is the residual policy's target-speed delta (ignored in recovery)."""

        cfg = self.config
        speed = max(state.speed_mps, 0.0)
        recovery = recovery_required(
            state, lateral_limit_m=cfg.recovery_lateral_limit_m, heading_limit_rad=cfg.recovery_heading_limit_rad
        )
        lookahead = cfg.recovery_lookahead_m if recovery else cfg.lookahead_m + cfg.lookahead_time_s * speed
        target_point = sample_centerline_lookahead(geometry, state.progress_m, [lookahead]).points[0]

        car = self.car_xz(state)
        car_yaw = math.atan2(float(state.tangent[2]), float(state.tangent[0])) + state.heading_error_rad
        bearing = math.atan2(float(target_point[2] - car[1]), float(target_point[0] - car[0]))
        alpha = (bearing - car_yaw + math.pi) % (2 * math.pi) - math.pi
        limit = cfg.steering_limit(speed)
        steering = _clamp(cfg.steering_gain * alpha, -limit, limit)

        if recovery:
            target_speed = cfg.recovery_target_speed_mps
            if speed < cfg.recovery_min_speed_mps:
                return ControllerCommand(steering, 1.0, 0.0, target_speed, True)
        else:
            target_speed = self.profile.target_at(state.progress_m + cfg.speed_preview_m)
            if target_speed_offset_mps != 0.0:
                target_speed = max(0.0, target_speed + target_speed_offset_mps)

        speed_error = target_speed - speed
        if speed_error < -cfg.brake_overspeed_mps:
            return ControllerCommand(steering, 0.0, 1.0, target_speed, recovery)
        throttle = _clamp(speed_error * cfg.throttle_speed_gain, 0.0, 1.0)
        # A jump's required speed is a floor: proportional throttle left A01 v3b 3 m/s
        # under it, so the car landed short (420 m), bounced and slid into a wall.
        if not recovery and speed_error > 0.0 and self._jump_locked(state.progress_m + cfg.speed_preview_m):
            throttle = 1.0
        return ControllerCommand(steering, throttle, 0.0, target_speed, recovery)

    def _jump_locked(self, progress_m: float) -> bool:
        is_locked = getattr(self.profile, "is_jump_locked", None)
        return bool(is_locked(progress_m)) if is_locked else False
