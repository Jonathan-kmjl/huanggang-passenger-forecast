import numpy as np


def mae(y, yhat) -> float:
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    return float(np.mean(np.abs(y - yhat)))


def rmse(y, yhat) -> float:
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    return float(np.sqrt(np.mean((y - yhat) ** 2)))


def mape(y, yhat) -> float:
    """Percent. Rows with y == 0 are left out. Empty input returns nan."""
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    mask = y > 0
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(np.abs((y[mask] - yhat[mask]) / y[mask])) * 100)


def wmape(y, yhat) -> float:
    """Weighted MAPE in percent: sum(|y - yhat|) / sum(|y|) * 100."""
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    denom = float(np.sum(np.abs(y)))
    if denom == 0 or len(y) == 0:
        return float("nan")
    return float(np.sum(np.abs(y - yhat)) / denom * 100)


def smape(y, yhat) -> float:
    """Symmetric MAPE in percent: mean(2*|y - yhat| / (|y| + |yhat|)) * 100."""
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    denom = np.abs(y) + np.abs(yhat)
    mask = denom > 0
    if mask.sum() == 0:
        return float("nan")
    return float(np.mean(2.0 * np.abs(y[mask] - yhat[mask]) / denom[mask]) * 100)


def pinball(y, yhat, alpha: float) -> float:
    y = np.asarray(y, dtype=float)
    yhat = np.asarray(yhat, dtype=float)
    err = y - yhat
    return float(np.mean(np.maximum(alpha * err, (alpha - 1) * err)))
