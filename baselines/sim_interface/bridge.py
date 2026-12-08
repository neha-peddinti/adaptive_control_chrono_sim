"""Lockstep connection to the C++ sim (src/baselines/baseline_sim.cpp) over stdin/stdout.

Each control step: read one "@S ..." truth line, then send "C <wheel_L> <wheel_R>".
The sim waits for every command, so controller compute time never affects the physics.
"""

import os
import subprocess
from pathlib import Path

from baselines.common import load_yaml

# Must match TRUTH_FIELDS in baseline_sim.cpp
TRUTH_FIELDS = (
    "t,x,y,z,roll,pitch,yaw,vx,vy,v_fwd,v_lat,yaw_rate_world,gyro_z,"
    "w0_angle,w1_angle,w2_angle,w3_angle,w0_speed,w1_speed,w2_speed,w3_speed,"
    "w0_torque,w1_torque,w2_torque,w3_torque,w0_sinkage,w1_sinkage,w2_sinkage,w3_sinkage,"
    "w0_kphi,w1_kphi,w2_kphi,w3_kphi"
).split(",")


class SimError(RuntimeError):
    pass


class SimProcess:
    def __init__(self, map_csv, start_pose, out_dir, control_dt, sim_cfg=None, uniform_kphi=None):
        cfg = sim_cfg or load_yaml("baselines/configs/sim.yaml")
        exe = Path(os.path.expanduser(cfg["executable"]))
        if not exe.exists():
            raise SimError(f"{exe} not found; build with colcon first")
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        args = [str(exe), "--map", str(map_csv), "--out_dir", str(out_dir),
                "--start", *(f"{v:.6f}" for v in start_pose),
                "--control_dt", str(control_dt), "--settle", str(cfg["settle"]),
                "--step", str(cfg["step"]), "--mesh", str(cfg["mesh"]),
                "--terrain_size", str(cfg["terrain_size"])]
        if cfg.get("psor"):
            args.append("--psor")
        if not cfg.get("body_domain", True):
            args.append("--no_body_domain")
        if uniform_kphi:
            args += ["--kphi", str(uniform_kphi)]
        env = dict(os.environ)
        lib = os.path.expanduser(cfg.get("library_dir", ""))
        if lib:
            env["LD_LIBRARY_PATH"] = lib + os.pathsep + env.get("LD_LIBRARY_PATH", "")
        self._stdout_log = open(out_dir / "sim_stdout.log", "w")
        self.proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)

    def read_truth(self):
        """Block until the next truth line; returns a dict of floats."""
        for line in self.proc.stdout:
            if line.startswith("@S "):
                vals = line[3:].strip().split(",")
                if len(vals) != len(TRUTH_FIELDS):
                    raise SimError(f"truth line has {len(vals)} fields, expected {len(TRUTH_FIELDS)}")
                return dict(zip(TRUTH_FIELDS, map(float, vals)))
            if line.startswith("@DONE"):
                break
            self._stdout_log.write(line)
        self._stdout_log.flush()
        raise SimError(f"sim exited (code {self.proc.poll()}); see {self._stdout_log.name}")

    def send(self, wheel_left, wheel_right):
        self.proc.stdin.write(f"C {wheel_left:.6f} {wheel_right:.6f}\n")
        self.proc.stdin.flush()

    def close(self):
        if self.proc.poll() is None:
            try:
                self.proc.stdin.write("Q\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=30)
            except (BrokenPipeError, subprocess.TimeoutExpired):
                self.proc.kill()
        self._stdout_log.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
