import numpy as np
import pandas as pd


def ANP(
    unweighted_supermatrix: pd.DataFrame,
    cluster_weights: pd.Series,
    criteria_clusters: str | list[str],
    goal_cluster: str = 'Goals',
    tol: float = 1e-8,
    max_iter: int = 1000
) -> pd.Series:

    # 1. Взвешивание суперматрицы (умножаем строки по уровню кластера)
    weighted_sm = unweighted_supermatrix.mul(cluster_weights, level=0, axis=0)

    # Нормализация столбцов (приводим сумму каждого столбца к 1)
    col_sums = weighted_sm.sum(axis=0)
    weighted_sm = weighted_sm.div(col_sums.replace(0, 1.0), axis=1)

    # 2. Поиск предельной суперматрицы
    M = weighted_sm.to_numpy()
    M_prev = M.copy()
    
    for _ in range(max_iter):
        M_next = np.linalg.matrix_power(M_prev, 2)
        if np.allclose(M_next, M_prev, atol=tol):
            break
        M_prev = M_next
    else:
        M_next = sum(np.linalg.matrix_power(M, i) for i in range(100, 120)) / 20.0

    limit_sm = pd.DataFrame(M_next, index=unweighted_supermatrix.index, columns=unweighted_supermatrix.columns)

    # 3. Извлечение и нормировка весов критериев
    criteria_weights = limit_sm.loc[criteria_clusters, goal_cluster]
    return criteria_weights / criteria_weights.sum()