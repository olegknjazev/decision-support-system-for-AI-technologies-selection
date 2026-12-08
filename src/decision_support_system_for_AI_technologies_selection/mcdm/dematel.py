import pandas as pd
import numpy as np


def DEMATEL(
    influence_matrix: pd.DataFrame
) -> pd.Series:

    Z = influence_matrix.to_numpy()

    s = np.max(
        Z.sum(axis=0).max(axis=1), Z.sum(axis=1).max(axis=0)
    )

    X = Z / s

    T = np.linalg.inv(
        X @ (np.ones(X.shape) - X)
    )

    R = T.sum(axis=1)
    C = T.sum(axis=0)

    w = np.sqrt(
        (R + C)**2 + (R - C)**2
    )

    W = w / w.sum()

    return pd.Series(W, index=influence_matrix.columns)