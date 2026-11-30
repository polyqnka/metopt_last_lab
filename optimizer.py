"""
Гибридный метод оптимизации PSO + Simulated Annealing.
Вариант №14. Тестовая функция Schaffer N.2.
"""

from __future__ import annotations

import numpy as np


DEFAULTS = {
    "pop_size": 40,
    "inertia": 0.7,
    "c1": 1.5,
    "c2": 1.5,
    "vmax_fraction": 0.2,
    "initial_temperature": 0.1,
    "cooling_rate": 0.995,
    "min_temperature": 1e-8,
    "leader_pool_fraction": 0.25,
    "use_pso": True,
    "use_sa": True,
}


class Budget:
    """Счётчик вычислений целевой функции."""

    def __init__(self, f, bounds, max_nfe, constraints=None, penalty=1e6):
        self.f = f
        self.max_nfe = max_nfe

        self.lo = np.array([b[0] for b in bounds], dtype=float)
        self.hi = np.array([b[1] for b in bounds], dtype=float)

        self.constraints = list(constraints or [])
        self.penalty = penalty

        self.nfe = 0
        self.best_x = None
        self.best_f = np.inf

        self.history = []
        self.switches = []
        self.snapshots = []

    @property
    def left(self):
        return self.max_nfe - self.nfe

    def clip(self, x):
        return np.clip(x, self.lo, self.hi)

    def violation(self, x):
        return sum(max(0.0, g(x)) for g in self.constraints)

    def eval(self, x):
        if self.nfe >= self.max_nfe:
            return np.inf

        x = self.clip(np.asarray(x, dtype=float))

        self.nfe += 1
        fx = float(self.f(x))

        violation = self.violation(x)
        value = fx + self.penalty * violation

        if violation == 0 and fx < self.best_f:
            self.best_f = fx
            self.best_x = x.copy()

        self.history.append(self.best_f)

        return value

    def stage(self, name):
        self.switches.append((self.nfe, name))

    def snap(self, name, points):
        points = np.asarray(points, dtype=float)
        self.snapshots.append(
            (self.nfe, name, points.copy())
        )

    def result(self):
        if self.best_x is None:
            x = (self.lo + self.hi) / 2
        else:
            x = self.best_x.copy()

        return {
            "x": x,
            "f": self.best_f,
            "nfe": self.nfe,
            "history": self.history,
            "switches": self.switches,
            "snapshots": self.snapshots,
        }


def accept_metropolis(old_value, new_value, temperature, rng):
    """Решение о принятии нового состояния по критерию Метрополиса."""

    if new_value <= old_value:
        return True

    if temperature <= 0:
        return False

    delta = new_value - old_value
    probability = np.exp(-min(delta / temperature, 700.0))

    return rng.random() < probability


def simulated_annealing(B, rng, budget, p):
    """Самостоятельный режим SA для сравнения с гибридом."""

    B.stage("Simulated Annealing")

    x = rng.uniform(B.lo, B.hi)
    current_value = B.eval(x)

    B.snap("начало SA", [x])

    temperature = p["initial_temperature"]
    initial_step = 0.05 * (B.hi - B.lo)

    while B.nfe < budget:
        temperature_ratio = (
            temperature / p["initial_temperature"]
        )

        step = initial_step * np.sqrt(
            max(temperature_ratio, 0.0)
        )

        candidate = B.clip(
            x + rng.normal(0.0, step)
        )

        candidate_value = B.eval(candidate)

        if accept_metropolis(
            current_value,
            candidate_value,
            temperature,
            rng
        ):
            x = candidate
            current_value = candidate_value

        temperature = max(
            temperature * p["cooling_rate"],
            p["min_temperature"]
        )

    B.snap("конец SA", [x])


def particle_swarm(B, rng, budget, p, use_sa=True):
    """PSO; при use_sa=True выбор лидера дополняется критерием Метрополиса."""

    B.stage("PSO + SA" if use_sa else "PSO")

    pop_size = min(p["pop_size"], budget - B.nfe)

    if pop_size <= 0:
        return

    positions = rng.uniform(
        B.lo,
        B.hi,
        size=(pop_size, 2)
    )

    vmax = p["vmax_fraction"] * (B.hi - B.lo)

    velocities = rng.uniform(
        -vmax,
        vmax,
        size=(pop_size, 2)
    )

    values = np.array([
        B.eval(position)
        for position in positions
    ])

    personal_positions = positions.copy()
    personal_values = values.copy()

    best_index = int(np.argmin(personal_values))

    leader = personal_positions[best_index].copy()
    leader_value = personal_values[best_index]

    temperature = p["initial_temperature"]

    B.snap("начало PSO", positions)

    half_budget = B.nfe + max(
        1,
        (budget - B.nfe) // 2
    )
    middle_saved = False

    while B.nfe < budget:

        if use_sa:
            pool_size = max(
                1,
                int(np.ceil(
                    pop_size * p["leader_pool_fraction"]
                ))
            )

            sorted_indices = np.argsort(personal_values)
            pool_indices = sorted_indices[:pool_size]

            candidate_index = int(rng.choice(pool_indices))

            candidate_leader = personal_positions[
                candidate_index
            ].copy()

            candidate_value = personal_values[candidate_index]

            if accept_metropolis(
                leader_value,
                candidate_value,
                temperature,
                rng
            ):
                leader = candidate_leader
                leader_value = candidate_value

        else:
            best_index = int(np.argmin(personal_values))
            leader = personal_positions[best_index].copy()
            leader_value = personal_values[best_index]

        r1 = rng.random((pop_size, 2))
        r2 = rng.random((pop_size, 2))

        velocities = (
            p["inertia"] * velocities
            + p["c1"] * r1 * (personal_positions - positions)
            + p["c2"] * r2 * (leader - positions)
        )

        velocities = np.clip(
            velocities,
            -vmax,
            vmax
        )

        positions = positions + velocities

        clipped_positions = np.clip(
            positions,
            B.lo,
            B.hi
        )

        hit_boundary = np.any(
            clipped_positions != positions,
            axis=1
        )

        velocities[hit_boundary] = 0.0
        positions = clipped_positions

        for i in range(pop_size):
            if B.nfe >= budget:
                break

            value = B.eval(positions[i])

            if value < personal_values[i]:
                personal_values[i] = value
                personal_positions[i] = positions[i].copy()

        if not middle_saved and B.nfe >= half_budget:
            B.snap("середина PSO", positions)
            middle_saved = True

        if use_sa:
            temperature = max(
                temperature * p["cooling_rate"],
                p["min_temperature"]
            )

    B.snap("конец PSO", positions)


def optimize(
    f,
    bounds,
    max_nfe=10_000,
    seed=None,
    constraints=None,
    **params
):
    """Основная функция. Интерфейс соответствует student_template."""

    p = {**DEFAULTS, **params}
    rng = np.random.default_rng(seed)

    B = Budget(
        f,
        bounds,
        max_nfe,
        constraints
    )

    if p["use_pso"]:
        particle_swarm(
            B,
            rng,
            max_nfe,
            p,
            use_sa=p["use_sa"]
        )
    else:
        simulated_annealing(
            B,
            rng,
            max_nfe,
            p
        )

    return B.result()