"""Regression tests for the v2.4 (R11) convention and background-formula fixes.

Run from the repository root:
    python3 -m unittest discover -s tests -p 'test_v24_refinements.py' -v
"""

from pathlib import Path
import json
import math
import unittest

import numpy as np
from scipy.special import lpmv, spherical_jn


ROOT = Path(__file__).resolve().parents[1]
PROB = ROOT / "scicode_verified" / "problems"
H5_PATH = ROOT / "scicode_verified" / "test_data_cleaned.h5"


def load_step(pid: int, step_no: str) -> dict:
    obj = json.loads((PROB / f"{pid}.json").read_text(encoding="utf-8"))
    return next(s for s in obj["sub_steps"] if s["step_number"] == step_no)


def y_gd(n: int, m: int, theta: float, phi: float) -> complex:
    """Gumerov-Duraiswami spherical harmonic convention from step 22.2."""
    am = abs(m)
    if am > n:
        return 0.0j
    # scipy.special.lpmv includes (-1)^am Condon-Shortley phase; strip it first
    p_cs_free = ((-1) ** am) * float(lpmv(am, n, np.cos(theta)))
    norm = math.sqrt((2 * n + 1) / (4.0 * math.pi) * math.factorial(n - am) / math.factorial(n + am))
    return ((-1) ** m) * norm * p_cs_free * np.exp(1j * m * phi)


def r_basis(n: int, m: int, k: float, vec: np.ndarray) -> complex:
    r = float(np.linalg.norm(vec))
    if r == 0.0:
        return (1.0 / math.sqrt(4.0 * math.pi) + 0.0j) if (n == 0 and m == 0) else 0.0j
    theta = math.acos(float(np.clip(vec[2] / r, -1.0, 1.0)))
    phi = math.atan2(float(vec[1]), float(vec[0]))
    return float(spherical_jn(n, k * r)) * y_gd(n, m, theta, phi)


def a_coeff(n: int, m: int) -> float:
    am = abs(m)
    if n < am:
        return 0.0
    return math.sqrt(((n + 1 + am) * (n + 1 - am)) / ((2 * n + 1) * (2 * n + 3)))


def b_coeff(n: int, m: int) -> float:
    if n < abs(m):
        return 0.0
    val = math.sqrt(((n - m - 1) * (n - m)) / ((2 * n - 1) * (2 * n + 1)))
    return val if m >= 0 else -val


def build_rr_table(k: float, z: float, n_max: int) -> dict:
    """Exact recursion from step 22.1."""
    L = 2 * n_max + 4
    rr = {}
    for l in range(L + 1):
        rr[(l, 0, 0)] = ((-1) ** l) * math.sqrt(2 * l + 1) * float(spherical_jn(l, k * z))
    for m in range(0, n_max + 1):
        denom = b_coeff(m + 1, -m - 1)
        for l in range(m + 1, L - m):
            t1 = b_coeff(l, -m - 1) * rr.get((l - 1, m, m), 0.0j)
            t2 = b_coeff(l + 1, m) * rr.get((l + 1, m, m), 0.0j)
            rr[(l, m + 1, m + 1)] = (t1 - t2) / denom
            rr[(l, m + 1, -(m + 1))] = rr[(l, m + 1, m + 1)]
    for m in range(-n_max, n_max + 1):
        am = abs(m)
        for n in range(am, n_max + 1):
            denom = a_coeff(n, m)
            for l in range(am, L - (n - am) - 1):
                lhs1 = a_coeff(n - 1, m) * rr.get((l, n - 1, m), 0.0j) if n - 1 >= am else 0.0j
                rhs1 = a_coeff(l, m) * rr.get((l + 1, n, m), 0.0j)
                rhs2 = a_coeff(l - 1, m) * rr.get((l - 1, n, m), 0.0j) if l - 1 >= am else 0.0j
                rr[(l, n + 1, m)] = (lhs1 - rhs1 + rhs2) / denom
    return rr


def build_t_table(Q: np.ndarray, n_max: int) -> dict:
    """Exact recursion from step 22.2."""
    Q = np.asarray(Q, dtype=float)
    # Spherical angles of original z axis [0, 0, 1] in rotated frame: coords are Q[:, 2]
    z_hat_rot = Q[:, 2]
    theta_p = math.acos(float(np.clip(z_hat_rot[2], -1.0, 1.0)))
    phi_p = math.atan2(float(z_hat_rot[1]), float(z_hat_rot[0]))
    T = {}
    for n in range(n_max + 1):
        pref = math.sqrt(4.0 * math.pi / (2 * n + 1))
        for v in range(-n, n + 1):
            T[(n, v, 0)] = pref * y_gd(n, -v, theta_p, phi_p)
    c_minus = (Q[0, 0] + Q[1, 1]) + 1j * (Q[0, 1] - Q[1, 0])
    c_plus = (Q[0, 0] - Q[1, 1]) + 1j * (Q[0, 1] + Q[1, 0])
    c_zero = 2.0 * (Q[2, 0] + 1j * Q[2, 1])
    for m in range(0, n_max):
        for n in range(m, n_max):
            denom = 2.0 * b_coeff(n + 1, -m - 1)
            for v in range(-(n + 1), n + 2):
                t_m = c_minus * b_coeff(n + 1, -v) * T.get((n, v - 1, m), 0.0j)
                t_p = c_plus * b_coeff(n + 1, v) * T.get((n, v + 1, m), 0.0j)
                t_0 = c_zero * a_coeff(n, v) * T.get((n, v, m), 0.0j)
                val = (t_m + t_p + t_0) / denom
                T[(n + 1, v, m + 1)] = val
                T[(n + 1, -v, -(m + 1))] = np.conj(val)
    return T


def rodrigues_z_to_r0(r0: np.ndarray) -> np.ndarray:
    d = float(np.linalg.norm(r0))
    if d == 0.0:
        return np.eye(3)
    u = r0 / d
    ez = np.array([0.0, 0.0, 1.0])
    c = float(np.dot(ez, u))
    if c > 1.0 - 1e-14:
        return np.eye(3)
    if c < -1.0 + 1e-14:
        return np.diag([1.0, -1.0, -1.0])
    axis = np.cross(ez, u)
    s = float(np.linalg.norm(axis))
    axis /= s
    K = np.array([[0.0, -axis[2], axis[1]],
                  [axis[2], 0.0, -axis[0]],
                  [-axis[1], axis[0], 0.0]])
    P = np.eye(3) + s * K + (1.0 - c) * (K @ K)
    return P.T  # Q = P^{-1}


class V24RefinementsTests(unittest.TestCase):
    def test_prompt_and_background_updates_present(self):
        s22_3 = load_step(22, "22.3")
        self.assertIn("\\psi(\\mathbf{r} - \\mathbf{r}_0) = \\sum BR_n^m R_n^m(\\mathbf{r})",
                      s22_3["step_description_prompt"])
        self.assertIn("T_l^{s \\nu}\\left(Q^{-1}\\right) T_n^{\\nu m}\\left(Q\\right)(R \\mid R)_{n l}^\\nu\\left(r_0\\right)",
                      s22_3["step_background"])
        self.assertIn("\\mathbf{r}_p = \\mathbf{r}_q - \\mathbf{r}_0", s22_3["step_background"])

        s80_7 = load_step(80, "80.7")
        self.assertIn(
            "For each particle independently, use the first-order approximation in dt to the probability of at least one collision per time step.",
            s80_7["step_description_prompt"],
        )

    def test_22_3_background_identity_holds_off_plane_and_matches_targets(self):
        k = 1.0
        r0 = np.array([0.3, 0.4, 0.5])
        rq = np.array([0.2, -0.35, 0.45])
        rp = rq - r0
        d = float(np.linalg.norm(r0))
        Q = rodrigues_z_to_r0(r0)
        N_max = 10
        rr = build_rr_table(k, d, N_max)
        T_Q = build_t_table(Q, N_max)
        T_Qi = build_t_table(Q.T, N_max)

        # Direct test of the basis identity at (n=1, m=0) and (n=2, m=1)
        for (n_lhs, m_lhs) in [(1, 0), (2, 1)]:
            exact_lhs = r_basis(n_lhs, m_lhs, k, rp)
            rhs_new = 0.0j
            rhs_old = 0.0j
            for nu in range(-n_lhs, n_lhs + 1):
                for l in range(abs(nu), N_max + 1):
                    for s in range(-l, l + 1):
                        r_lq = r_basis(l, s, k, rq)
                        rhs_new += T_Qi[(l, s, nu)] * T_Q[(n_lhs, nu, m_lhs)] * rr[(n_lhs, l, nu)] * r_lq
                        rhs_old += T_Q[(l, s, nu)] * T_Qi[(n_lhs, nu, m_lhs)] * rr[(l, n_lhs, nu)] * r_lq
            self.assertLess(abs(exact_lhs - rhs_new), 1e-12)
            self.assertGreater(abs(exact_lhs - rhs_old), 1e-2)

        # If test_data_cleaned.h5 is available locally, verify all 5 frozen 22.3 targets
        if H5_PATH.exists():
            import h5py
            with h5py.File(H5_PATH, "r") as h5:
                test_r0s = [
                    np.array([0.5, 0.0, 0.0]),
                    np.array([0.5, 0.5, 0.0]),
                    np.array([0.5, 1.0, 0.0]),
                    np.array([0.0, 0.5, 0.0]),
                    np.array([0.3, 0.4, 0.5]),
                ]
                N_t = 5
                # Input B has only B_{l'=1}^{s'=0} = 1, querying output BR_{n=2}^{m=1}
                # Substituting R_{l'}^{s'}(r - r0) = sum_{nu, l, s} T_l^{s,nu}(Q^-1) T_{l'}^{nu,s'}(Q) (R|R)_{l',l}^nu R_l^s(r)
                # => BR_n^m = sum_{l',s',nu} B_{l'}^{s'} T_n^{m,nu}(Q^-1) T_{l'}^{nu,s'}(Q) (R|R)_{l',n}^nu(r0)
                for idx, vec in enumerate(test_r0s, start=1):
                    target = h5[f"22.3/test{idx}/var1"][()]
                    dist = float(np.linalg.norm(vec))
                    Q_case = rodrigues_z_to_r0(vec)
                    rr_case = build_rr_table(1.0, dist, N_t)
                    t_q = build_t_table(Q_case, N_t)
                    t_qi = build_t_table(Q_case.T, N_t)
                    lp, sp = 1, 0
                    n_out, m_out = 2, 1
                    br = sum(
                        t_qi[(n_out, m_out, nu)] * t_q[(lp, nu, sp)] * rr_case[(lp, n_out, nu)]
                        for nu in range(-min(lp, n_out), min(lp, n_out) + 1)
                    )
                    self.assertTrue(np.allclose(br, target), f"mismatch on 22.3 test{idx}: {br} vs {target}")

    def test_80_7_first_order_discretization_vs_exact_poisson(self):
        dt = 0.001
        nu = 0.2 / dt  # nu * dt = 0.2
        rng = np.random.default_rng(0)
        # First-order p = nu * dt -> geometric waiting time with mean dt / (nu * dt) = 1 / nu
        p_first = nu * dt
        waits_first = rng.geometric(p_first, size=50000) * dt
        rel_err_first = abs((1.0 / np.mean(waits_first)) - nu) / nu
        self.assertLess(rel_err_first, 0.05)

        # Exact Poisson step probability p = 1 - exp(-nu * dt) -> differs by ~9.4% > 5% threshold
        p_exact = 1.0 - np.exp(-nu * dt)
        waits_exact = rng.geometric(p_exact, size=50000) * dt
        rel_err_exact = abs((1.0 / np.mean(waits_exact)) - nu) / nu
        self.assertGreater(rel_err_exact, 0.08)


if __name__ == "__main__":
    unittest.main()
