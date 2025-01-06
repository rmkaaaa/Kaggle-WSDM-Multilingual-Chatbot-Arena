from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path("data")
SEED = 42


def read_pairs(split):
    df = pd.read_parquet(DATA / f"{split}.parquet")
    if not df.id.is_unique or df.empty:
        raise ValueError("Expected one pair per ID")
    return df


def validate(df):
    if df[["prompt", "response_a", "response_b"]].isna().any().any():
        raise ValueError("Incomplete text")
    if "winner" in df and set(df.winner) != {"model_a", "model_b"}:
        raise ValueError("Unexpected winner")
