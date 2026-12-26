import numpy as np
import pandas as pd

RAW_FEATURES = ["GP", "MIN", "PTS", "FGS", "FGA", "3PM", "3PA", "FTM", "FTA",
                "OREB", "DREB", "AST", "STL", "BLK", "TOV"]


def _div(a, b, fill):
    """Pembagian aman. Jika penyebut 0, hasilnya `fill` (0 atau NaN)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return np.divide(a, b, out=np.full_like(a, fill), where=b != 0)


def _base(X, fill):
    X = pd.DataFrame(X).copy()
    X["FG_pct"] = _div(X["FGS"], X["FGA"], fill)
    X["3P_pct"] = _div(X["3PM"], X["3PA"], fill)
    X["FT_pct"] = _div(X["FTM"], X["FTA"], fill)
    X["REB"] = X["OREB"] + X["DREB"]
    X["PTS_per_MIN"] = _div(X["PTS"], X["MIN"], fill)
    X["AST_TOV"] = _div(X["AST"], X["TOV"], fill)
    X["STOCKS"] = X["STL"] + X["BLK"]
    return X


def add_features_v1(X):
    """Eksperimen A: baseline, penyebut nol diisi 0."""
    return _base(X, 0.0)


def add_features_v2(X):
    """Eksperimen B: penyebut nol -> NaN (diimputasi di Pipeline) + indikator NO_3PA."""
    X = _base(X, np.nan)
    X["NO_3PA"] = (X["3PA"] == 0).astype(int)
    return X


def add_features_v3(X):
    """Eksperimen C: B + fitur efisiensi tambahan."""
    X = add_features_v2(X)
    X["REB_per_MIN"] = _div(X["REB"], X["MIN"], np.nan)
    X["AST_per_MIN"] = _div(X["AST"], X["MIN"], np.nan)
    X["TOV_per_MIN"] = _div(X["TOV"], X["MIN"], np.nan)
    X["FGA_per_MIN"] = _div(X["FGA"], X["MIN"], np.nan)
    X["FT_rate"] = _div(X["FTA"], X["FGA"], np.nan)
    X["3PA_rate"] = _div(X["3PA"], X["FGA"], np.nan)
    return X
