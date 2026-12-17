"""C2 scoring from archived per-frame measurements, independent of GC-VAT reward."""
from collections import Counter
import math
from statistics import mean
from .protocol import FORMAL, HZ


def score(seed, frames):
    last = frames[-1]
    route = last["route_mode"]
    horizon = {"weave": 1920, "figure-eight": 3000}[route]
    n = len(frames)
    if n > horizon:
        raise ValueError("Too many frames")
    checks = valid = visible = 0
    crossings = []
    for i, f in enumerate(frames, 1):
        if (f["episode_duration_steps"] != horizon or f["route_mode"] != route or
                not math.isclose(f["time"], i/HZ, abs_tol=1e-7)):
            raise ValueError(f"{seed}: wrong frame, route, or denominator")
        if not checks <= f["route_checkpoints_reached"] <= min(checks + 1, 4):
            raise ValueError(f"{seed}: checkpoint order")
        checks = int(f["route_checkpoints_reached"])
        z_out = not 1.3 <= f["z"] <= 4.7
        xy_out = abs(f["x"]) > 20.5 or abs(f["y"]) > 41.5
        unsafe = bool(f["collision"] or z_out or xy_out)
        if unsafe and i != n:
            raise ValueError("Frames after termination")
        ok = bool(f["visible"] and 1.5 <= f["distance"] <= 2.5 and not unsafe)
        if ok != f["valid"]:
            raise ValueError(f"{seed} frame {i}: frozen scoring mismatch")
        valid += ok
        visible += int(f["visible"])
        if f["target_crossing"]:
            crossings.append(dict(time_s=float(f["time"]), altitude_m=float(f["target_z"]),
                                  vertical_speed_mps=float(f["target_vz"])))
    if not unsafe and n != horizon:
        raise ValueError("Incomplete episode cannot be scored")
    reason = ("collision" if last["collision"] else "above_altitude_limit" if last["z"] > 4.7
              else "below_altitude_limit" if z_out else "horizontal_boundary" if xy_out
              else "completed")
    return dict(seed=seed, route_mode=route, steps=n, horizon_steps=horizon,
                valid_frames=valid, visible_frames=visible, valid=valid/horizon,
                visible=visible/horizon, collision=bool(last["collision"]), altitude_breach=z_out,
                horizontal_breach=xy_out, end_reason=reason, end_time_s=n/HZ,
                final_altitude_m=float(last["z"]), route_checkpoints_reached=checks,
                safe_full_route=not unsafe,
                success_at_95_percent=not unsafe and checks == 4 and valid/horizon >= .95,
                target_first_crossing_direction=int(last["target_first_crossing_direction"]),
                target_crossings=crossings)


def summary(rows):
    wins = sum(e["success_at_95_percent"] for e in rows)
    return dict(episodes=len(rows), successes=wins, success_rate=wins/len(rows),
                valid_rate=mean(e["valid"] for e in rows),
                visible_rate=mean(e["visible"] for e in rows),
                safe_full_routes=sum(e["safe_full_route"] for e in rows),
                all_checkpoints=sum(e["route_checkpoints_reached"] == 4 for e in rows),
                collisions=sum(e["collision"] for e in rows),
                altitude_boundaries=sum(e["altitude_breach"] for e in rows),
                horizontal_boundaries=sum(e["horizontal_breach"] for e in rows),
                end_reasons=dict(Counter(e["end_reason"] for e in rows)))


def rank(candidate):
    s = candidate["summary"]
    return (s["successes"], s["valid_rate"], s["safe_full_routes"], s["visible_rate"],
            -candidate["steps"])


def compare(new, reference):
    for group in (new, reference):
        if tuple(e["seed"] for e in group) != FORMAL:
            raise ValueError("Missing, duplicate, or reordered formal results")
    key = "success_at_95_percent"
    for a, b in zip(new, reference):
        for field in ("route_mode", "horizon_steps", "target_first_crossing_direction"):
            if a[field] != b[field]:
                raise ValueError(f"{a['seed']}: {field} mismatch")
        end = min(a["steps"], b["steps"]) / HZ
        matched = [[c for c in e["target_crossings"] if c["time_s"] <= end + 1e-7]
                   for e in (a, b)]
        if len(matched[0]) != len(matched[1]):
            raise ValueError(f"{a['seed']}: crossing count mismatch")
        for x, y in zip(*matched):
            for field in ("time_s", "altitude_m", "vertical_speed_mps"):
                if not math.isclose(x[field], y[field], rel_tol=1e-8, abs_tol=1e-7):
                    raise ValueError(f"{a['seed']}: target {field} mismatch")
    return dict(gained=[a["seed"] for a, b in zip(new, reference) if a[key] and not b[key]],
                lost=[a["seed"] for a, b in zip(new, reference) if b[key] and not a[key]],
                success_delta_pp=100*mean(int(a[key])-int(b[key]) for a, b in zip(new, reference)),
                valid_delta_pp=100*mean(a["valid"]-b["valid"] for a, b in zip(new, reference)),
                visible_delta_pp=100*mean(a["visible"]-b["visible"] for a, b in zip(new, reference)),
                per_seed=[dict(seed=a["seed"], success_change=int(a[key])-int(b[key]),
                               valid_delta_pp=100*(a["valid"]-b["valid"]),
                               visible_delta_pp=100*(a["visible"]-b["visible"]))
                          for a, b in zip(new, reference)])
