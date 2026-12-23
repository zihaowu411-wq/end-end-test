"""Time and freshness checks for a 20 Hz Project AirSim control boundary."""
from dataclasses import dataclass


CONTROL_PERIOD_NS = 50_000_000


@dataclass(frozen=True)
class FrameFence:
    """Wait for each internal render; only the last frame reaches the policy."""

    step_ns: int = 12_500_000
    update_ns: int = 1_000_000
    capture_interval_ns: int = 12_000_000
    timeout_s: float = 5.0

    def __post_init__(self):
        if self.step_ns <= 0 or CONTROL_PERIOD_NS % self.step_ns:
            raise ValueError("Internal step must evenly divide 50 ms")
        if not (0 < self.capture_interval_ns < self.step_ns):
            raise ValueError("Capture interval must be shorter than an internal step")
        if self.update_ns <= 0 or self.timeout_s <= 0 or self.timeout_s == float("inf"):
            raise ValueError("Update and timeout limits must be finite and positive")
        if not self.timeout_s == self.timeout_s:
            raise ValueError("Timeout must be finite")

    def scene_clock(self):
        return {
            "type": "steppable",
            "step-ns": self.step_ns,
            "real-time-update-rate": self.update_ns,
            "pause-on-start": True,
        }

    def advance(self, world, inbox):
        """Advance exactly one action period; a broken fence is an infrastructure error.

        Test target state and observer state must be committed before calling this.
        Intermediate renderer frames are fenced but are not policy observations.
        """
        start = int(world.get_sim_time())
        for offset in range(self.step_ns, CONTROL_PERIOD_NS + 1, self.step_ns):
            when = start + offset
            world.continue_for_sim_time(self.step_ns, wait_until_complete=False)
            packet = inbox.wait(when, self.timeout_s)
            if int(packet["time_stamp"]) != when:
                raise RuntimeError(f"Unexpected RGB stamp; expected {when}")
        actual = int(world.get_sim_time())
        if actual != start + CONTROL_PERIOD_NS:
            raise RuntimeError(f"Unexpected simulation time {actual} from {start}")
        return packet
