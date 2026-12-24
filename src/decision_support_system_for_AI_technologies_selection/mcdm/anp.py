import numpy as np
import pandas as pd


def ANP(
    unweighted_supermatrix: pd.DataFrame,
    cluster_weights: pd.DataFrame,
    criteria_clusters: str | list[str],
    goal_cluster: str = 'goal',
    tol: float = 1e-8,
    max_iter: int = 1000
) -> pd.Series:

    # 1. Взвешивание суперматрицы (умножаем строки по уровню кластера)
    
    idx = unweighted_supermatrix.index
    cols = unweighted_supermatrix.columns

    all_clusters = idx.get_level_values(1).unique()
    row_clusters = idx.get_level_values(1)
    col_clusters = cols.get_level_values(1)

    cw = cluster_weights.reindex(columns=all_clusters, fill_value=0.0)
    # Строки goal в cw отсутствуют -> reindex по row_clusters даст NaN -> заполняем 0
    weight_matrix = pd.DataFrame(
        cw.reindex(index=row_clusters, columns=col_clusters, fill_value=0.0).to_numpy(),
        index=idx,
        columns=cols,
    )
    
    weighted_sm = unweighted_supermatrix * weight_matrix

    # Нормализация столбцов (приводим сумму каждого столбца к 1)
    col_sums = weighted_sm.sum(axis=0)
    safe_sums = col_sums.where(col_sums != 0, 1.0)
    weighted_sm = weighted_sm.div(safe_sums, axis=1)

    # 2. Поиск предельной суперматрицы
    M = weighted_sm.to_numpy(dtype=float)
    M_prev = M.copy()
    converged = False
    for _ in range(max_iter):
        M_next = M_prev @ M_prev
        if np.allclose(M_next, M_prev, atol=tol):
            converged = True
            break
        M_prev = M_next
    if not converged:
        M_next = sum(np.linalg.matrix_power(M, k) for k in range(100, 120)) / 20.0

    limit_sm = pd.DataFrame(M_next, index=idx, columns=cols)

    # 3. Извлечение и нормировка весов критериев
    criteria_weights = limit_sm.loc[criteria_clusters, goal_cluster]
    total = criteria_weights.sum()

    return criteria_weights / total if total != 0 else criteria_weights