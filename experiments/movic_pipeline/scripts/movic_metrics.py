"""Frame-wise Hungarian matching for slot rollout error."""

import numpy as np


def hungarian_assignment(cost: np.ndarray) -> np.ndarray:
    """Return a deterministic minimum-cost assignment for a square matrix."""

    if cost.ndim != 2 or cost.shape[0] != cost.shape[1]:
        raise ValueError(f"expected square cost matrix, got {cost.shape}")
    size = cost.shape[0]
    row_potential = np.zeros(size + 1, dtype=np.float64)
    column_potential = np.zeros(size + 1, dtype=np.float64)
    matching = np.zeros(size + 1, dtype=np.int64)
    predecessor = np.zeros(size + 1, dtype=np.int64)
    for row in range(1, size + 1):
        matching[0] = row
        minimum = np.full(size + 1, np.inf, dtype=np.float64)
        used = np.zeros(size + 1, dtype=bool)
        column = 0
        while True:
            used[column] = True
            active_row = matching[column]
            delta = np.inf
            next_column = 0
            for candidate_column in range(1, size + 1):
                if used[candidate_column]:
                    continue
                current = (
                    float(cost[active_row - 1, candidate_column - 1])
                    - row_potential[active_row]
                    - column_potential[candidate_column]
                )
                if current < minimum[candidate_column]:
                    minimum[candidate_column] = current
                    predecessor[candidate_column] = column
                if minimum[candidate_column] < delta:
                    delta = minimum[candidate_column]
                    next_column = candidate_column
            for candidate_column in range(size + 1):
                if used[candidate_column]:
                    row_potential[matching[candidate_column]] += delta
                    column_potential[candidate_column] -= delta
                else:
                    minimum[candidate_column] -= delta
            column = next_column
            if matching[column] == 0:
                break
        while True:
            previous = predecessor[column]
            matching[column] = matching[previous]
            column = previous
            if column == 0:
                break
    assignment = np.empty(size, dtype=np.int64)
    for column in range(1, size + 1):
        assignment[matching[column] - 1] = column - 1
    return assignment


def per_frame_hungarian_mse(prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Return one matched slot MSE per video and time step."""
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if prediction.shape != target.shape or prediction.ndim != 4:
        raise ValueError(f"expected matched (B,T,S,D), got {prediction.shape}/{target.shape}")
    if not np.isfinite(prediction).all() or not np.isfinite(target).all():
        raise ValueError("slot values must be finite")
    videos, steps, slots, _ = prediction.shape
    errors = np.empty((videos, steps), dtype=np.float64)
    rows = np.arange(slots)
    for video in range(videos):
        for step in range(steps):
            predicted_slots = prediction[video, step]
            target_slots = target[video, step]
            cost = np.mean(np.square(predicted_slots[:, None] - target_slots[None]), axis=2)
            errors[video, step] = np.mean(cost[rows, hungarian_assignment(cost)])
    return errors
