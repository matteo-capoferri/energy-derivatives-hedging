"""Score used by the audited normal replay."""
import numpy as np


def rms(values):
    return float(np.sqrt(np.mean(np.asarray(values)**2)))


def scores(s):
    v = np.asarray(s)
    return dict(n=len(v), mse=rms(v)**2, rmse=rms(v), bias=float(v.mean()), variance=float(v.var()),
                cumulative=float(v.sum()))
