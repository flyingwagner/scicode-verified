"""Regression tests for the v2.3 (R10) verifier and specification fixes.

Run from the repository root:
    python3 -m unittest discover -s tests -p 'test_v23_refinements.py' -v
"""

from pathlib import Path
import itertools
import json
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PROB = ROOT / "scicode_verified" / "problems"


def load_step(pid: int, step_no: str) -> dict:
    obj = json.loads((PROB / f"{pid}.json").read_text(encoding="utf-8"))
    return next(s for s in obj["sub_steps"] if s["step_number"] == step_no)


class EpochV23FixesTests(unittest.TestCase):
    def test_prompt_clarifications_present(self):
        s13_9 = load_step(13, "13.9")
        self.assertIn("inner boundary first", s13_9["step_description_prompt"])
        self.assertIn("outgoing-wave boundary condition on the outer boundary", s13_9["step_description_prompt"])

        s13_13 = load_step(13, "13.13")
        s13_15 = load_step(13, "13.15")
        self.assertIn("excluding t = 0", s13_13["function_header"])
        self.assertIn("excluding the initial t = 0 state", s13_15["step_description_prompt"])
        self.assertIn("excluding `t = 0`", s13_15["function_header"])

        s52_2 = load_step(52, "52.2")
        self.assertIn("1e-8", s52_2["step_description_prompt"])

        s64_6 = load_step(64, "64.6")
        self.assertNotIn("set epsilon = sigma = m = 1", s64_6["step_description_prompt"])
        self.assertIn("k_B = 1", s64_6["step_description_prompt"])

    def test_79_1_catches_mass_and_omega_exponent_bugs(self):
        step = load_step(79, "79.1")
        tc3 = step["test_cases"][3]
        target3 = [0.39775, 1.045]

        def valid_verlet(v0, x0, m, dt, omega):
            a0 = (-m * omega**2 * x0) / m
            vh = v0 + 0.5 * a0 * dt
            x1 = x0 + vh * dt
            a1 = (-m * omega**2 * x1) / m
            v1 = vh + 0.5 * a1 * dt
            return [v1, x1]

        def buggy_mass_verlet(v0, x0, m, dt, omega):
            # Missing /m division (passes when m=1.0)
            vh = v0 - 0.5 * m * omega**2 * x0 * dt
            x1 = x0 + vh * dt
            v1 = vh - 0.5 * m * omega**2 * x1 * dt
            return [v1, x1]

        def buggy_omega_verlet(v0, x0, m, dt, omega):
            # Uses omega instead of omega**2 (passes when omega=1.0)
            vh = v0 - 0.5 * omega * x0 * dt
            x1 = x0 + vh * dt
            v1 = vh - 0.5 * omega * x1 * dt
            return [v1, x1]

        exec(tc3, {"np": np, "Verlet": valid_verlet, "target": target3})
        with self.assertRaises(AssertionError):
            exec(tc3, {"np": np, "Verlet": buggy_mass_verlet, "target": target3})
        with self.assertRaises(AssertionError):
            exec(tc3, {"np": np, "Verlet": buggy_omega_verlet, "target": target3})

    def test_50_1_accepts_metropolis_and_rejects_shortcuts(self):
        tc = load_step(50, "50.1")["test_cases"][0]

        def valid_metropolis(spins, N, T, J, num_steps):
            s = np.array(spins, dtype=float, copy=True)
            for _ in range(num_steps * N):
                i = np.random.randint(0, N)
                dE = 2.0 * s[i] * float(J[i] @ s)
                if dE <= 0.0 or np.random.rand() < np.exp(-dE / T):
                    s[i] = -s[i]
            return s

        def greedy_zero_temp(spins, N, T, J, num_steps):
            s = np.array(spins, dtype=float, copy=True)
            for _ in range(num_steps * N):
                i = np.random.randint(0, N)
                if 2.0 * s[i] * float(J[i] @ s) <= 0.0:
                    s[i] = -s[i]
            return s

        def double_counted_dE(spins, N, T, J, num_steps):
            s = np.array(spins, dtype=float, copy=True)
            for _ in range(num_steps * N):
                i = np.random.randint(0, N)
                dE = 4.0 * s[i] * float(J[i] @ s)
                if dE <= 0.0 or np.random.rand() < np.exp(-dE / T):
                    s[i] = -s[i]
            return s

        exec(tc, {"np": np, "find_equilibrium": valid_metropolis, "target": True})
        with self.assertRaises(AssertionError):
            exec(tc, {"np": np, "find_equilibrium": greedy_zero_temp, "target": True})
        with self.assertRaises(AssertionError):
            exec(tc, {"np": np, "find_equilibrium": double_counted_dE, "target": True})

    def test_64_6_accepts_valid_gcmc_and_rejects_deletion_sign_bug(self):
        tc = load_step(64, "64.6")["test_cases"][0]

        def make_gcmc(deletion_sign_bug=False):
            def gcmc(initial_positions, L, T, mu, sigma, epsilon, mass, num_steps,
                     prob_insertion, prob_deletion, disp_size):
                pos = np.asarray(initial_positions, dtype=float) % L
                beta = 1.0 / T
                Lam = float(np.sqrt(beta / (2.0 * np.pi * mass)))
                V = float(L ** 3)

                def pair_e(r_vec, others):
                    if len(others) == 0 or epsilon == 0:
                        return 0.0
                    diff = others - r_vec
                    diff -= L * np.round(diff / L)
                    r2 = np.sum(diff * diff, axis=1)
                    if np.any(r2 < 1e-12):
                        return np.inf
                    sr6 = (sigma * sigma / r2) ** 3
                    return float(np.sum(4.0 * epsilon * (sr6 * sr6 - sr6)))

                U = 0.0
                for idx in range(len(pos) - 1):
                    U += pair_e(pos[idx], pos[idx + 1:])
                e_tr = np.empty(num_steps, dtype=float)
                n_tr = np.empty(num_steps, dtype=float)
                tracker = {"Insertion": [0, 0], "Deletion": [0, 0], "Move": [0, 0]}

                for step in range(num_steps):
                    u = np.random.rand()
                    n_cur = len(pos)
                    if u < prob_insertion:
                        tracker["Insertion"][0] += 1
                        r_new = np.random.rand(3) * L
                        dE = pair_e(r_new, pos)
                        if not np.isinf(dE):
                            acc = (V / (Lam**3 * (n_cur + 1))) * np.exp(beta * (mu - dE))
                            if np.random.rand() < min(1.0, acc):
                                pos = np.vstack([pos, r_new]) if n_cur else r_new.reshape(1, 3)
                                U += dE
                                tracker["Insertion"][1] += 1
                    elif u < prob_insertion + prob_deletion:
                        tracker["Deletion"][0] += 1
                        if n_cur > 0:
                            k = np.random.randint(0, n_cur)
                            others = np.delete(pos, k, axis=0)
                            e_rem = pair_e(pos[k], others)
                            # True dU = -e_rem -> -beta*dU - beta*mu = +beta*e_rem - beta*mu
                            exp_arg = beta * (-mu - e_rem) if deletion_sign_bug else beta * (-mu + e_rem)
                            acc = (Lam**3 * n_cur / V) * np.exp(exp_arg)
                            if np.random.rand() < min(1.0, acc):
                                pos = others
                                U -= e_rem
                                tracker["Deletion"][1] += 1
                    else:
                        tracker["Move"][0] += 1
                        if n_cur > 0:
                            k = np.random.randint(0, n_cur)
                            others = np.delete(pos, k, axis=0)
                            e_old = pair_e(pos[k], others)
                            r_try = (pos[k] + (np.random.rand(3) - 0.5) * disp_size) % L
                            e_new = pair_e(r_try, others)
                            if not np.isinf(e_new):
                                dE = e_new - e_old
                                if dE <= 0.0 or np.random.rand() < np.exp(-beta * dE):
                                    pos[k] = r_try
                                    U += dE
                                    tracker["Move"][1] += 1
                    e_tr[step] = U
                    n_tr[step] = len(pos)
                return e_tr, n_tr, tracker, Lam
            return gcmc

        exec(tc, {"np": np, "itertools": itertools, "GCMC": make_gcmc(False), "target": True})
        with self.assertRaises(AssertionError):
            exec(tc, {"np": np, "itertools": itertools, "GCMC": make_gcmc(True), "target": True})

    def test_14_2_statistical_false_negative_rate_below_1e3(self):
        tc0 = load_step(14, "14.2")["test_cases"][0]
        self.assertIn("Navg = 12000", tc0)


if __name__ == "__main__":
    unittest.main()
