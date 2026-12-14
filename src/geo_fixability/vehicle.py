"""
3DOF kinematic vehicle and waypoint-guidance interface (issue #30).

This is the trajectory layer for the fixability study and the seam where
Project Lodestone can later drop in a real autopilot. Downstream code (PCRB,
PF, features) only consumes ``positions`` and ``times`` (and optionally
``headings``), so any guidance law that implements :class:`Guidance` works
without changes elsewhere.

Model
-----
State ``[x, y, psi]`` (east, north [m]; heading [rad], 0 = east, CCW positive).
Constant speed ``v`` [m/s]; commanded turn rate saturated at ``omega_max``
[rad/s] (minimum turn radius ``v / omega_max``). Integrated exactly for a
constant turn rate over each step (no Euler drift on arcs).

Families
--------
All are expressed as waypoint lists and flown by the same vehicle:
``star``, ``lawnmower``, ``transect`` (straight line at a heading),
``random_waypoints``, ``figure8``, and ``dubins`` (shortest Dubins path between
two poses, flown directly as arcs and lines).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


def _wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


@dataclass
class VehicleState:
    x: float
    y: float
    psi: float


class Guidance(Protocol):
    """A guidance law: maps the current state to a commanded turn rate.

    Implementations may keep internal state (current waypoint index, etc.).
    ``done`` signals that the mission is complete.
    """

    done: bool

    def command(self, state: VehicleState, v: float, dt: float) -> float: ...


@dataclass
class WaypointGuidance:
    """Line-of-sight waypoint follower with acceptance radius.

    Turn-rate command is proportional to the heading error toward the active
    waypoint (gain ``k`` [1/s]), saturated by the vehicle. A waypoint is
    accepted when within ``accept_radius`` [m].
    """

    waypoints: np.ndarray
    accept_radius: float = 5.0
    k: float = 1.0
    idx: int = 0
    done: bool = False

    def command(self, state: VehicleState, v: float, dt: float) -> float:
        while self.idx < len(self.waypoints):
            wx, wy = self.waypoints[self.idx]
            if math.hypot(wx - state.x, wy - state.y) > self.accept_radius:
                break
            self.idx += 1
        if self.idx >= len(self.waypoints):
            self.done = True
            return 0.0
        wx, wy = self.waypoints[self.idx]
        err = _wrap(math.atan2(wy - state.y, wx - state.x) - state.psi)
        return self.k * err


@dataclass
class Vehicle3DOF:
    """Constant-speed unicycle with a turn-rate limit."""

    speed: float
    omega_max: float = math.radians(10.0)

    def step(self, s: VehicleState, omega_cmd: float, dt: float) -> VehicleState:
        w = max(-self.omega_max, min(self.omega_max, omega_cmd))
        v = self.speed
        if abs(w) < 1e-9:
            return VehicleState(s.x + v * dt * math.cos(s.psi), s.y + v * dt * math.sin(s.psi), s.psi)
        psi1 = s.psi + w * dt
        r = v / w
        return VehicleState(
            s.x + r * (math.sin(psi1) - math.sin(s.psi)),
            s.y - r * (math.cos(psi1) - math.cos(s.psi)),
            _wrap(psi1),
        )


def fly(
    vehicle: Vehicle3DOF,
    guidance: Guidance,
    start: VehicleState,
    dt: float = 1.0,
    max_time: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate the vehicle under a guidance law.

    Stops when the guidance reports ``done`` or ``max_time`` is reached.

    Returns
    -------
    positions : ndarray (N, 2) [m]; headings : ndarray (N,) [rad]; times : ndarray (N,) [s]
    """
    if max_time is None:
        max_time = 1e7
    n_max = int(max_time / dt) + 1
    pos = [(start.x, start.y)]
    hdg = [start.psi]
    s = start
    for _ in range(1, n_max):
        w = guidance.command(s, vehicle.speed, dt)
        if guidance.done:
            break
        s = vehicle.step(s, w, dt)
        pos.append((s.x, s.y))
        hdg.append(s.psi)
    positions = np.asarray(pos)
    return positions, np.asarray(hdg), np.arange(len(positions)) * dt


# ---------------------------------------------------------------------------
# Waypoint families
# ---------------------------------------------------------------------------


def star_waypoints(D: float, n_arms: int = 8) -> np.ndarray:
    pts = []
    for i in range(n_arms):
        a = 2.0 * math.pi * i / n_arms
        pts += [(D * math.cos(a), D * math.sin(a)), (0.0, 0.0)]
    return np.asarray(pts)


def lawnmower_waypoints(width: float, height: float, spacing: float) -> np.ndarray:
    n = max(1, int(round(height / spacing)))
    ys = np.linspace(-height / 2, height / 2, n + 1)
    pts = []
    for i, y in enumerate(ys):
        xs = (-width / 2, width / 2) if i % 2 == 0 else (width / 2, -width / 2)
        pts += [(xs[0], y), (xs[1], y)]
    return np.asarray(pts)


def transect_waypoints(length: float, heading_deg: float) -> np.ndarray:
    a = math.radians(heading_deg)
    h = length / 2.0
    return np.asarray([(-h * math.cos(a), -h * math.sin(a)), (h * math.cos(a), h * math.sin(a))])


def random_waypoints(n: int, half_width: float, rng: np.random.Generator) -> np.ndarray:
    return rng.uniform(-half_width, half_width, size=(n, 2))


def figure8_waypoints(A: float, n: int = 32) -> np.ndarray:
    t = np.linspace(0, 2 * math.pi, n + 1)
    return np.stack([A * np.sin(t), A * np.sin(t) * np.cos(t)], axis=1)


# ---------------------------------------------------------------------------
# Dubins shortest path (LSL, RSR, LSR, RSL, RLR, LRL)
# ---------------------------------------------------------------------------


def _mod2pi(a: float) -> float:
    return a % (2.0 * math.pi)


def dubins_path(q0: tuple[float, float, float], q1: tuple[float, float, float], rho: float):
    """Shortest Dubins path between poses (x, y, psi) with turn radius ``rho``.

    Returns ``(word, (t, p, q))`` with segment lengths normalised by ``rho``.
    """
    dx, dy = q1[0] - q0[0], q1[1] - q0[1]
    D = math.hypot(dx, dy)
    d = D / rho
    th = _mod2pi(math.atan2(dy, dx))
    a = _mod2pi(q0[2] - th)
    b = _mod2pi(q1[2] - th)
    sa, sb, ca, cb, cab = math.sin(a), math.sin(b), math.cos(a), math.cos(b), math.cos(a - b)
    cands = {}
    p2 = 2 + d * d - 2 * cab + 2 * d * (sa - sb)
    if p2 >= 0:
        tmp = math.atan2(cb - ca, d + sa - sb)
        cands["LSL"] = (_mod2pi(-a + tmp), math.sqrt(p2), _mod2pi(b - tmp))
    p2 = 2 + d * d - 2 * cab + 2 * d * (sb - sa)
    if p2 >= 0:
        tmp = math.atan2(ca - cb, d - sa + sb)
        cands["RSR"] = (_mod2pi(a - tmp), math.sqrt(p2), _mod2pi(-b + tmp))
    p2 = -2 + d * d + 2 * cab + 2 * d * (sa + sb)
    if p2 >= 0:
        p = math.sqrt(p2)
        tmp = math.atan2(-ca - cb, d + sa + sb) - math.atan2(-2.0, p)
        cands["LSR"] = (_mod2pi(-a + tmp), p, _mod2pi(-_mod2pi(b) + tmp))
    p2 = -2 + d * d + 2 * cab - 2 * d * (sa + sb)
    if p2 >= 0:
        p = math.sqrt(p2)
        tmp = math.atan2(ca + cb, d - sa - sb) - math.atan2(2.0, p)
        cands["RSL"] = (_mod2pi(a - tmp), p, _mod2pi(b - tmp))
    tmp = (6.0 - d * d + 2 * cab + 2 * d * (sa - sb)) / 8.0
    if abs(tmp) <= 1:
        p = _mod2pi(2 * math.pi - math.acos(tmp))
        t = _mod2pi(a - math.atan2(ca - cb, d - sa + sb) + p / 2.0)
        cands["RLR"] = (t, p, _mod2pi(a - b - t + p))
    tmp = (6.0 - d * d + 2 * cab + 2 * d * (sb - sa)) / 8.0
    if abs(tmp) <= 1:
        p = _mod2pi(2 * math.pi - math.acos(tmp))
        t = _mod2pi(-a - math.atan2(ca - cb, d + sa - sb) + p / 2.0)
        cands["LRL"] = (t, p, _mod2pi(_mod2pi(b) - a - t + p))
    word = min(cands, key=lambda k: sum(cands[k]))
    return word, cands[word]


def fly_dubins(
    q0: tuple[float, float, float], q1: tuple[float, float, float], speed: float, omega_max: float, dt: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fly the shortest Dubins path open-loop (exact arcs and lines), sampled at k*dt.

    Consecutive chained calls each restart at t=0, so a sub-dt remainder at the
    end of each path is dropped (path length error < v*dt per path)."""
    rho = speed / omega_max
    word, segs = dubins_path(q0, q1, rho)
    veh = Vehicle3DOF(speed, omega_max)
    # Segment start states and durations, then sample exactly at k*dt.
    starts, durs, rates = [], [], []
    st = VehicleState(*q0)
    for ch, L in zip(word, segs):
        w = {"L": omega_max, "R": -omega_max, "S": 0.0}[ch]
        T = L * rho / speed
        starts.append(st)
        durs.append(T)
        rates.append(w)
        st = veh.step(st, w, T)
    T_total = sum(durs)
    n = int(math.floor(T_total / dt + 1e-9)) + 1
    pos, hdg = [], []
    edges = np.cumsum([0.0] + durs)
    for k in range(n):
        t = k * dt
        j = min(int(np.searchsorted(edges, t, side="right")) - 1, len(durs) - 1)
        sk = veh.step(starts[j], rates[j], t - edges[j])
        pos.append((sk.x, sk.y))
        hdg.append(sk.psi)
    positions = np.asarray(pos)
    return positions, np.asarray(hdg), np.arange(len(positions)) * dt


# ---------------------------------------------------------------------------
# Convenience: one entry point used by the pipeline
# ---------------------------------------------------------------------------


@dataclass
class TrajectorySpec:
    """What to fly. ``path_length`` [m] is honoured by truncation or repetition."""

    family: str
    speed: float
    path_length: float
    omega_max_deg_s: float = 10.0
    dt: float = 1.0
    heading_deg: float = 0.0
    n_random: int = 8
    seed: int = 0
    extra: dict = field(default_factory=dict)


def generate(spec: TrajectorySpec) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate ``positions, headings, times`` for a trajectory family.

    The flown path is truncated to ``spec.path_length`` (the waypoint pattern
    is repeated if it is shorter), so speed x duration is honoured exactly.
    """
    v, L = spec.speed, spec.path_length
    om = math.radians(spec.omega_max_deg_s)
    rng = np.random.default_rng(spec.seed)
    fam = spec.family
    if fam == "star":
        wps = star_waypoints(L / 16.0)
    elif fam == "lawnmower":
        n_lanes = int(spec.extra.get("n_lanes", 8))
        side = L / (n_lanes + 2)          # (n_lanes+1) passes of length side + turns ~ L
        wps = lawnmower_waypoints(side, side, side / n_lanes)
    elif fam == "transect":
        wps = transect_waypoints(L, spec.heading_deg)
    elif fam == "random_waypoints":
        half = spec.extra.get("half_width", L / (2.0 * spec.n_random))
        wps = random_waypoints(spec.n_random, half, rng)
    elif fam == "figure8":
        wps = figure8_waypoints(L / 12.0)
    elif fam == "dubins":
        # Chain of shortest Dubins paths through random poses until length L.
        half = spec.extra.get("half_width", L / 16.0)
        q0 = (0.0, 0.0, math.radians(spec.heading_deg))
        P, H = [np.array([[0.0, 0.0]])], [np.array([q0[2]])]
        flown = 0.0
        while flown < L:
            q1 = (*rng.uniform(-half, half, 2), rng.uniform(-math.pi, math.pi))
            p, h, _ = fly_dubins(q0, q1, v, om, spec.dt)
            P.append(p[1:]); H.append(h[1:])
            flown += v * spec.dt * (len(p) - 1)
            q0 = (p[-1, 0], p[-1, 1], h[-1])
        return _truncate(np.concatenate(P), np.concatenate(H), v, L, spec.dt)
    else:
        raise ValueError(f"unknown trajectory family {fam!r}")

    start_psi = math.atan2(wps[0][1], wps[0][0]) if fam == "star" else math.radians(spec.heading_deg)
    start = VehicleState(0.0, 0.0, start_psi) if fam in ("star", "figure8") else VehicleState(*wps[0], start_psi)
    route = wps if fam in ("star", "figure8") else wps[1:]
    if fam == "transect":
        start = VehicleState(*wps[0], math.radians(spec.heading_deg))
    accept = max(1.0, 0.5 * v * spec.dt)
    max_time = L / v
    pos_all, hdg_all = [np.array([[start.x, start.y]])], [np.array([start.psi])]
    s = start
    veh = Vehicle3DOF(v, om)
    flown = 0.0
    while flown < L - 1e-6:
        g = WaypointGuidance(np.asarray(route), accept_radius=accept, k=2.0)
        p, h, _ = fly(veh, g, s, spec.dt, max_time=max_time)
        if len(p) < 2:
            break
        pos_all.append(p[1:])
        hdg_all.append(h[1:])
        flown += v * spec.dt * (len(p) - 1)
        s = VehicleState(p[-1, 0], p[-1, 1], h[-1])
    pos = np.concatenate(pos_all)
    hdg = np.concatenate(hdg_all)
    return _truncate(pos, hdg, v, L, spec.dt)


def _truncate(pos, hdg, v, L, dt):
    n = int(round(L / (v * dt))) + 1
    if len(pos) < n:
        # extend straight along final heading (only for families that ended early)
        k = n - len(pos)
        steps = np.arange(1, k + 1) * v * dt
        ext = pos[-1] + np.stack([np.cos(hdg[-1]) * steps, np.sin(hdg[-1]) * steps], axis=1)
        pos = np.concatenate([pos, ext])
        hdg = np.concatenate([hdg, np.full(k, hdg[-1])])
    pos, hdg = pos[:n], hdg[:n]
    return pos, hdg, np.arange(n) * dt


#: Approximate spatial span (side of bounding box) as a fraction of path length,
#: used by the design to size maps. Turn-radius overshoot is added separately.
SPAN_FRACTION = {
    "star": 2.0 / 16.0,
    "lawnmower": 1.0 / 10.0,
    "transect": 1.0,
    "random_waypoints": 1.0 / 8.0,
    "figure8": 1.0 / 6.0,
    "dubins": 1.0 / 8.0,
}


def span_m(family: str, path_length: float, speed: float, omega_max_deg_s: float) -> float:
    """Bounding-box side [m] a trajectory needs, including turn-radius overshoot."""
    rho = speed / math.radians(omega_max_deg_s)
    return SPAN_FRACTION[family] * path_length + 4.0 * rho
