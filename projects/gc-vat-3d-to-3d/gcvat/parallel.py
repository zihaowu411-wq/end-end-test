"""Spawn one isolated gz partition per actor. Reset events never become PPO samples."""
import multiprocessing as mp
import traceback

import numpy as np

from .environment import make_env


def _worker(pipe, engine, folder, stage, seed, color_seed):
    env = None
    try:
        import cv2
        cv2.setNumThreads(1)
        # A partition alone does not isolate UDP discovery traffic. Give each
        # worker's client, simulation and request process a dedicated pair.
        import os
        index = int(folder.name.split('-')[-1])
        if not 0 <= index < 35:
            raise ValueError("Bad worker index")
        os.environ["GZ_DISCOVERY_MSG_PORT"] = str(17620 + 2*index)
        os.environ["GZ_DISCOVERY_SRV_PORT"] = str(17621 + 2*index)
        # Cold-start retry only, prior to the first real action. Retain every log.
        for attempt in range(3):
            dest = folder if attempt == 0 else folder.with_name(folder.name+f"-startup-{attempt}")
            home = dest / "home"
            home.mkdir(parents=True, exist_ok=False)
            os.environ.update(HOME=str(home), GZ_HOMEDIR=str(home))
            try:
                env = make_env(engine, dest, stage, color_seed=color_seed)
                frame, _ = env.reset(seed=seed)
                # Verify assets and motion of each new world before its first training step.
                import json
                from xml.etree import ElementTree as ET
                models=[m.get("name") for m in ET.parse(dest / "world.sdf").getroot().find("world").findall("model")]
                poles=[x for x in models if x.startswith("pillar")]
                z=np.asarray(env.target_altitudes)
                info=dict(stage=stage, seed=seed, models=models, initial_horizon=int(env.duration),
                          minimum_z=float(z.min()),maximum_z=float(z.max()),vertical_range=float(np.ptp(z)))
                if stage=="B":
                    if poles or np.ptp(z)<1 or not (min(env.target_turn_rates)<0<max(env.target_turn_rates)):
                        raise RuntimeError("Expected obstacle-free B with alternating turns and vertical motion")
                elif stage=="C1":
                    if len(poles)!=1 or not env.smooth_c1_route or env.c1_pillar_count!=1 or len(env.crossing_steps)!=1 or env.duration!=440:
                        raise RuntimeError("Expected randomized smooth 22-second single-pillar flight")
                    info.update(pillar=[float(x) for x in env.pillar_center], side=int(env.route_side))
                elif stage=="C2":
                    if len(env.crossing_steps)!=4 or len(env.layout.pillars)!=16 or len([x for x in models if x.startswith('c2_pillar_')])!=16:
                        raise RuntimeError("Expected four C2 encounters and 16 pillars")
                else:
                    raise ValueError(stage)
                with (dest/"world-check.json").open("x") as f:json.dump(info,f,allow_nan=False)
                break
            except RuntimeError as exc:
                if env is not None:
                    env.close()
                    env = None
                if attempt == 2 or not any(x in str(exc) for x in ("Gazebo step timed out", "Gazebo did not provide", "Gazebo rejected")):
                    raise
                print(f"Cold start retry {attempt+1} for {folder}: {exc}", flush=True)
        pipe.send((True, frame))
        while True:
            action = pipe.recv()
            if action is None:
                break
            frame, r, failed, timeout, info = env.step(action)
            done = failed or timeout
            if done:
                frame, _ = env.reset()
            pipe.send((True, (frame, r, done, bool(info["valid"]), bool(info["visible"]),
                              bool(info["collision"]))))
    except (EOFError, BrokenPipeError):
        pass
    except BaseException:
        pipe.send((False, traceback.format_exc()))
    finally:
        if env is not None:
            env.close()
        pipe.close()


class SwitchStage(Exception):
    """Algorithm 1 cleared a partial rollout before the next PPO update."""


class Workers:
    def __init__(self, engine, folder, stage, seeds, colors, curriculum=None):
        self.members = []
        self.gate = curriculum
        self.switch = False
        self.steps = 0
        self.stats = np.zeros(5, dtype=np.float64)
        if len(seeds) != len(colors) or not seeds:
            raise ValueError("Worker seed count")
        self.size = len(seeds)
        ctx = mp.get_context("spawn")
        try:
            initial = []
            for i, (seed, color) in enumerate(zip(seeds, colors)):
                parent, child = ctx.Pipe()
                proc = ctx.Process(target=_worker, args=(
                    child, engine, folder / f"sim-{i:02}", stage, seed, color))
                proc.start()
                child.close()
                self.members.append((parent, proc))
                # Stagger renderer creation to limit initialization pressure.
                initial.append(self._receive(parent))
            self.frames = np.stack(initial)
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _receive(pipe):
        if not pipe.poll(120):
            raise TimeoutError("Gazebo worker did not reply within 120 s")
        ok, value = pipe.recv()
        if not ok:
            raise RuntimeError(value)
        return value

    def step(self, actions):
        if len(actions) != self.size:
            raise ValueError("Action count")
        for (pipe, _), a in zip(self.members, actions):
            pipe.send(int(a))
        results = [self._receive(pipe) for pipe, _ in self.members]
        self.steps += self.size
        frames, r, done, valid, visible, collisions = zip(*results)
        self.stats += [sum(xs) for xs in (r, done, valid, visible, collisions)]
        if self.gate is not None and self.gate.observe(r):
            from .protocol import ROLLOUT
            self.switch = True
            if self.steps % (self.size * ROLLOUT):
                raise SwitchStage
        self.frames = np.stack(frames)
        return self.frames, np.asarray(r, np.float32), np.asarray(done, np.float32)

    def close(self):
        for pipe, _ in self.members:
            try:
                pipe.send(None)
            except (BrokenPipeError, EOFError, OSError):
                pass
        for pipe, proc in self.members:
            # A pending worker may still be sending its last observation.
            try:
                if pipe.poll(.1):
                    pipe.recv()
            except (EOFError, OSError):
                pass
            pipe.close()
            proc.join(15)
            if proc.is_alive():
                proc.terminate()
                proc.join(5)
        self.members.clear()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
