"""C2 scoring independent of the optimizer and of D-VAT reward."""
from collections import Counter
from statistics import mean
import math
from .config import FIRST_SEED, LAST_SEED


def score(row):
    z = row["final_altitude_m"]
    distance_event = row.get("distance_event", "")
    if distance_event not in ("", "too_far", "too_close"):
        raise ValueError(f"Unknown distance event: {distance_event}")
    full = (not distance_event and row["steps"] == row["horizon_steps"] and not row["collision"]
            and not row["ended_early"] and 1.3 <= z <= 4.7)
    reason = ("collision" if row["collision"] else "above_altitude_limit" if z > 4.7
              else "below_altitude_limit" if z < 1.3 else "horizontal_boundary"
              if row.get("outside_boundary", False) else distance_event if distance_event
              else "horizontal_boundary" if row["ended_early"] else "completed")
    return dict(safe_full_route=full, end_reason=reason, altitude_breach=not 1.3 <= z <= 4.7,
                success_at_95_percent=full and row["route_checkpoints_reached"] == 4
                and row["valid"] >= .95)


def summarize(rows):
    wins = sum(e["success_at_95_percent"] for e in rows)
    return dict(episodes=len(rows), successes=wins, success_rate=wins/len(rows),
                valid_rate=mean(e["valid"] for e in rows),
                visible_rate=mean(e["visible"] for e in rows),
                collisions=sum(e["collision"] for e in rows),
                altitude_boundaries=sum(e["altitude_breach"] for e in rows),
                above_altitude_limit=sum(e["final_altitude_m"] > 4.7 for e in rows),
                below_altitude_limit=sum(e["final_altitude_m"] < 1.3 for e in rows),
                safe_full_routes=sum(e["safe_full_route"] for e in rows),
                all_checkpoints=sum(e["route_checkpoints_reached"] == 4 for e in rows),
                too_far_events=sum(e.get("distance_event") == "too_far" for e in rows),
                too_close_events=sum(e.get("distance_event") == "too_close" for e in rows),
                end_reasons=dict(Counter(e["end_reason"] for e in rows)))


def paired(rows, reference):
    expected = list(range(FIRST_SEED, LAST_SEED + 1))
    for group in (rows, reference):
        if [r["seed"] for r in group] != expected:
            raise ValueError("Incomplete or reordered C2 reference panel")
    for a, b in zip(rows, reference):
        for key in ("route_mode", "horizon_steps", "target_first_crossing_direction"):
            if a[key] != b[key]:
                raise ValueError(f"Seed {a['seed']}: {key} mismatch")
        for x, y in zip(a["target_crossings"], b["target_crossings"]):
            for key in ("time_s", "altitude_m", "vertical_speed_mps"):
                if not math.isclose(x[key], y[key], rel_tol=1e-8, abs_tol=1e-7):
                    raise ValueError(f"Seed {a['seed']}: target crossing mismatch")
    key = "success_at_95_percent"
    return dict(gained=[a["seed"] for a, b in zip(rows, reference) if a[key] and not b[key]],
                lost=[a["seed"] for a, b in zip(rows, reference) if b[key] and not a[key]],
                success_delta_pp=100*mean(int(a[key])-int(b[key]) for a, b in zip(rows, reference)),
                valid_delta_pp=100*mean(a["valid"]-b["valid"] for a, b in zip(rows, reference)))
