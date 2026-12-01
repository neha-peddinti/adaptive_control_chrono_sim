"""Path-tracking MPC (CasADi Opti + IPOPT), shared by every baseline.

State x = (px, py, yaw), input u = (wheel_L, wheel_R) in rad/s. Each baseline's
model enters only through the parameters (A, b) of the twist prediction
[v, omega] = A u + b, which are updated every solve.
"""

import time

import casadi as ca
import numpy as np

from baselines.models.base import twist_to_wheel


class MPC:
    def __init__(self, cfg):
        self.N = N = int(cfg["horizon"])
        self.dt = dt = float(cfg["dt"])
        w = cfg["weights"]
        umax = float(cfg["wheel_speed_max"])

        opti = ca.Opti()
        X = opti.variable(3, N + 1)
        U = opti.variable(2, N)
        self.p_x0 = opti.parameter(3)
        self.p_ref = opti.parameter(3, N)       # reference poses at steps 1..N
        self.p_uref = opti.parameter(2, N)      # nominal wheel speeds of the reference twist
        self.p_A = opti.parameter(2, 2)
        self.p_b = opti.parameter(2)
        self.p_uprev = opti.parameter(2)

        opti.subject_to(X[:, 0] == self.p_x0)
        cost = 0
        for k in range(N):
            twist = self.p_A @ U[:, k] + self.p_b
            v, om = twist[0], twist[1]
            yaw_mid = X[2, k] + 0.5 * dt * om
            opti.subject_to(X[:, k + 1] == X[:, k] + dt * ca.vertcat(v * ca.cos(yaw_mid), v * ca.sin(yaw_mid), om))
            e_pos = X[0:2, k + 1] - self.p_ref[0:2, k]
            cost += w["position"] * ca.sumsqr(e_pos)
            cost += w["heading"] * (1 - ca.cos(X[2, k + 1] - self.p_ref[2, k]))
            cost += w["wheel_speed"] * ca.sumsqr(U[:, k] - self.p_uref[:, k])
            du = U[:, k] - (self.p_uprev if k == 0 else U[:, k - 1])
            cost += w["wheel_speed_change"] * ca.sumsqr(du)
        opti.subject_to(opti.bounded(-umax, ca.vec(U), umax))
        opti.minimize(cost)
        opti.solver("ipopt", {"print_time": False, "ipopt.print_level": 0, "ipopt.sb": "yes",
                              "ipopt.max_iter": int(cfg.get("ipopt_max_iter", 100))})
        self.opti, self.X, self.U = opti, X, U
        self._X_guess = None
        self._U_guess = None

    def solve(self, x0, ref_poses, ref_twists, A, b, u_prev):
        """Returns (u0, predicted states 3x(N+1), stats dict)."""
        x0 = np.asarray(x0, float)
        ref = np.array(ref_poses, float)
        # shift reference yaw by multiples of 2*pi so it is continuous with the current yaw
        ref[2] = x0[2] + np.unwrap(np.concatenate([[0.0], ref[2] - x0[2]]))[1:]
        uref = np.column_stack([twist_to_wheel(t) for t in np.asarray(ref_twists).T])

        o = self.opti
        o.set_value(self.p_x0, x0)
        o.set_value(self.p_ref, ref)
        o.set_value(self.p_uref, uref)
        o.set_value(self.p_A, A)
        o.set_value(self.p_b, b)
        o.set_value(self.p_uprev, u_prev)
        if self._U_guess is None:
            o.set_initial(self.U, uref)
            o.set_initial(self.X, np.column_stack([x0, ref]))
        else:
            o.set_initial(self.U, self._U_guess)
            o.set_initial(self.X, self._X_guess)

        t0 = time.perf_counter()
        try:
            sol = o.solve()
            U, X, ok = sol.value(self.U), sol.value(self.X), True
        except RuntimeError:
            U, X, ok = o.debug.value(self.U), o.debug.value(self.X), False
        solve_ms = 1000.0 * (time.perf_counter() - t0)
        U = np.atleast_2d(U)
        X = np.atleast_2d(X)
        if not np.all(np.isfinite(U)):
            U = np.tile(np.asarray(u_prev, float)[:, None], (1, self.N))
            ok = False
        # shift for the next warm start
        self._U_guess = np.column_stack([U[:, 1:], U[:, -1:]])
        self._X_guess = np.column_stack([X[:, 1:], X[:, -1:]])
        return U[:, 0], X, {"solve_ms": solve_ms, "solve_ok": int(ok)}
