import pandas as pd
import numpy as np
from typing import Literal


def _to_crisp(A):
    """A: (J, K, 4) -> (J, K)."""
    return A.mean(axis=-1)


def _create_dict_of_results(Q_idx_sorted, Q, S, R, alternatives_names, from_=0, to=None):
    idx = Q_idx_sorted[from_:to]
    return {alternatives_names[i]: {"Q": q, "S": s, "R": r}
            for i, q, s, r in zip(idx, Q[idx], S[idx], R[idx])}


def VIKOR(
        v: float, 
        alternatives: pd.DataFrame, 
        weights: pd.Series, 
        regime: Literal["alpha", "gamma"]
    ) -> dict:

    A = alternatives.to_numpy()
    w = weights[alternatives.columns].to_numpy()
    
    J = A.shape[0]
    DQ = 1 / (J - 1)

    C = _to_crisp(A)

    f_max = C.max(axis=0)
    f_min = C.min(axis=0)

    S = np.sum(
        w * (f_max - C) / (f_max - f_min), 
        axis=1
    )
    R = np.max(
        w * (f_max - C) / (f_max - f_min),
        axis=1
    )
    S_min = S.min(axis=0)
    S_max = S.max(axis=0)
    R_min = R.min(axis=0)
    R_max = R.max(axis=0)

    Q = v * (S - S_min) / (S_max - S_min) + (1 - v) * (R - R_min) / (R_max - R_min)

    S_idx_sorted = np.argsort(S)
    R_idx_sorted = np.argsort(R)
    Q_idx_sorted = np.argsort(Q)
    Q_sorted = np.sort(Q)

    alternatives_names = alternatives.index.to_list()

    if regime == "gamma":

        return {"alternatives_ranking": _create_dict_of_results(Q_idx_sorted, Q, S, R, alternatives_names)}

    elif regime == "alpha":

        C1 = Q_sorted[0] - Q_sorted[1] >= DQ
        C2 = Q_idx_sorted[0] == S_idx_sorted[0] or Q_idx_sorted[0] == R_idx_sorted[0]
        aM = np.flatnonzero(Q_sorted - Q_sorted[0] < DQ)[-1] + 1

        if C1:
            if C2:
                return {
                    "best_alternative": _create_dict_of_results(Q_idx_sorted, Q, S, R, alternatives_names, 0, 1),
                    "others": _create_dict_of_results(Q_idx_sorted, Q, S, R, alternatives_names, 1, None),
                }
            return {
                "best_alternatives": _create_dict_of_results(Q_idx_sorted, Q, S, R, alternatives_names, 0, 2),
                "others": _create_dict_of_results(Q_idx_sorted, Q, S, R, alternatives_names, 2, None)
            }
        return {
            "best_alternatives": _create_dict_of_results(Q_idx_sorted, Q, S, R, alternatives_names, 0, aM),
            "others": _create_dict_of_results(Q_idx_sorted, Q, S, R, alternatives_names, aM, None)
        }