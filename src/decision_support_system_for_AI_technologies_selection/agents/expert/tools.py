verdicts = {
    True: "is consistency",
    False: "not consistency"
}

def matrix_consistency_check(matrix: list[list[float]]):

    cr = None

    return {
        "value": cr,
        "verdict": verdicts[cr < 0.1],
    }