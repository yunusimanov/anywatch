"""Speed, type I error and detection delay of the sequential tools.

Run with ``python benchmarks/bench_sequential.py``. The script prints a
small table; it is not part of the test suite.
"""

from __future__ import annotations

import time

import numpy as np

from anywatch.drift import ChangeDetector
from anywatch.sequential import BettingCS, BettingEProcess, EmpiricalBernsteinCS

N_OBS = 2000
N_REPS = 200


def throughput() -> None:
    rng = np.random.default_rng(0)
    x = rng.binomial(1, 0.9, size=20000).astype(float)
    tools = {
        "BettingEProcess": lambda: BettingEProcess(0.9, keep_history=False),
        "EmpiricalBernsteinCS": lambda: EmpiricalBernsteinCS(keep_history=False),
        "BettingCS (grid 1000)": lambda: BettingCS(grid_size=1000, keep_history=False),
        "ChangeDetector": lambda: ChangeDetector(0.9),
    }
    print("Throughput on 20 000 observations")
    for name, make in tools.items():
        tool = make()
        start = time.perf_counter()
        tool.update(x)
        elapsed = time.perf_counter() - start
        print(f"  {name:<24s} {len(x) / elapsed:>12,.0f} obs/s")


def type_one_error_and_power() -> None:
    rng = np.random.default_rng(1)
    print(f"\nRejection rate of H0: mean >= 0.90 (alpha = 0.05, {N_OBS} obs, {N_REPS} reps)")
    for true_mean in (0.92, 0.90, 0.88, 0.86, 0.84):
        rejected, delays = 0, []
        for _ in range(N_REPS):
            test = BettingEProcess(0.9, "less", 0.05, keep_history=False)
            test.update(rng.binomial(1, true_mean, size=N_OBS))
            if test.rejected:
                rejected += 1
                delays.append(test.rejection_time)
        delay = f"{np.median(delays):7.0f}" if delays else "      -"
        print(f"  true mean {true_mean:.2f}: rate {rejected / N_REPS:5.3f}, median delay {delay}")


def interval_width() -> None:
    rng = np.random.default_rng(2)
    x = rng.binomial(1, 0.93, size=N_OBS)
    eb = EmpiricalBernsteinCS(keep_history=False).update(x)
    bet = BettingCS(keep_history=False).update(x)
    print(f"\nInterval width after {N_OBS} observations with mean 0.93")
    print(f"  EmpiricalBernsteinCS {eb.width:.4f}")
    print(f"  BettingCS            {bet.width:.4f}")


if __name__ == "__main__":
    throughput()
    type_one_error_and_power()
    interval_width()
