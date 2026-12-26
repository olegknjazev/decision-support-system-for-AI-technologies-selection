import numpy as np
from scipy.optimize import linprog


_GRADE_COMPARISON = {
    "одинаковая важность":      (1, 1, 1),
    "слабое превосходство":     (2/3, 1, 3/2),
    "умеренное превосходство":  (3/2, 2, 5/2),
    "сильное превосходство":    (5/2, 3, 7/2),
    "абсолютное превосходство": (7/2, 4, 9/2),
}

_CRI_THRESHOLD = 0.1


def _defuzz_gmir(tfn):
    """Дефаззификация треугольного числа методом GMIR."""
    l, m, u = tfn
    return (l + 4.0 * m + u) / 6.0


def _term_to_crisp(term):
    """Лингвистический терм -> crisp через GMIR."""
    return _defuzz_gmir(_GRADE_COMPARISON[term])


def _input_consistency(best_to_others, others_to_worst, best, worst):
    """Входной коэффициент согласованности CR^I (Liang et al., 2020)."""
    a_bw = _term_to_crisp(best_to_others[worst])

    # Если лучший и худший равны (a_bw == 1.0), все остальные оценки тоже должны быть 1.0
    if np.isclose(a_bw, 1.0):
        for name in best_to_others:
            if not np.isclose(_term_to_crisp(best_to_others[name]), 1.0) or \
               not np.isclose(_term_to_crisp(others_to_worst[name]), 1.0):
                return 1.0
        return 0.0

    max_cri = 0.0
    denom = a_bw * (a_bw - 1.0)

    deviations = {}

    for name in best_to_others:
        if name == best or name == worst:
            continue
        a_bj = _term_to_crisp(best_to_others[name])
        a_jw = _term_to_crisp(others_to_worst[name])
        deviation = abs(a_bj * a_jw - a_bw)
        cri_j = deviation / denom
        max_cri = max(max_cri, cri_j)
        deviations[name] = {
            "best_to_other": best_to_others[name],
            "other_to_worst": others_to_worst[name],
            "abs_diff": deviation,
        }

    return (min(1.0, max_cri), deviations)  # Ограничиваем сверху 1.0 для корректной шкалы [0, 1]


def BWM(
    criterias: list[str],
    best: str,
    worst: str,
    best_to_others: dict[str, str],
    others_to_worst: dict[str, str],
) -> dict:

    n = len(criterias)
    if n < 2:
        raise ValueError("Нужно минимум 2 критерия.")
    if len(set(criterias)) != n:
        raise ValueError("Названия критериев должны быть уникальными.")
    if best not in criterias or worst not in criterias:
        raise ValueError("best и worst должны входить в criteria.")

    # Деффазификация лингвистических термов методом GRIM
    a_b = np.array([_term_to_crisp(best_to_others[c]) for c in criterias], dtype=float)
    a_w = np.array([_term_to_crisp(others_to_worst[c]) for c in criterias], dtype=float)

    # Проверка входной согласованности до оптимизации
    cri, deviations = _input_consistency(best_to_others, others_to_worst, best, worst)

    if cri > _CRI_THRESHOLD:
        return {
            "status": "failed",
            "cri": cri,
            "deviations": deviations,
            "best": best,
            "worst": worst,
        }

    idx = {name: i for i, name in enumerate(criterias)}
    b, w = idx[best], idx[worst]

    if not np.isclose(a_b[b], 1.0) or not np.isclose(a_w[w], 1.0):
        raise ValueError("Должно выполняться a_BB = 1 и a_WW = 1.")
    if np.any(a_b <= 0) or np.any(a_w <= 0):
        raise ValueError("Оценки должны быть положительными.")

    c_obj = np.zeros(n + 1, dtype=float)
    c_obj[n] = 1.0

    rows_ub: list[np.ndarray] = []
    rhs_ub: list[float] = []

    for j in range(n):
        if j != b:
            r1 = np.zeros(n + 1, dtype=float)
            r1[b], r1[j], r1[n] = 1.0, -a_b[j], -1.0
            rows_ub.append(r1); rhs_ub.append(0.0)

            r2 = np.zeros(n + 1, dtype=float)
            r2[b], r2[j], r2[n] = -1.0, a_b[j], -1.0
            rows_ub.append(r2); rhs_ub.append(0.0)

        if j != w and j != b:  # j != b исключает дублирование ограничения для пары (best, worst)
            r3 = np.zeros(n + 1, dtype=float)
            r3[j], r3[w], r3[n] = 1.0, -a_w[j], -1.0
            rows_ub.append(r3); rhs_ub.append(0.0)

            r4 = np.zeros(n + 1, dtype=float)
            r4[j], r4[w], r4[n] = -1.0, a_w[j], -1.0
            rows_ub.append(r4); rhs_ub.append(0.0)

    a_eq = np.zeros((1, n + 1), dtype=float)
    a_eq[0, :n] = 1.0
    b_eq = np.array([1.0], dtype=float)

    res = linprog(
        c=c_obj,
        A_ub=np.vstack(rows_ub),
        b_ub=np.array(rhs_ub, dtype=float),
        A_eq=a_eq,
        b_eq=b_eq,
        bounds=[(0.0, None)] * (n + 1),
        method="highs",
    )
    if not res.success:
        raise RuntimeError(f"Задача ЛП не решена: {res.message}")

    w_opt = res.x[:n]
    xi = float(res.x[n])

    weights = {name: float(val) for name, val in zip(criterias, w_opt)}
    
    return {
        "status": "success",
        "weights": weights, 
        "cri": cri,
        "xi": xi, 
    }