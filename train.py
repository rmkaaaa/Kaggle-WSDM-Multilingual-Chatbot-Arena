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


def split_pairs(df):
    groups = df.prompt.str.strip().str.casefold()
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    fit, val = next(split.split(df, groups=groups))
    assert set(groups.iloc[fit]).isdisjoint(groups.iloc[val])
    return fit, val


def features(prompt, reply):
    x = pd.DataFrame(index=reply.index)
    x["chars"] = np.log1p(reply.str.len())
    x["words"] = np.log1p(reply.str.count(r"\S+"))
    x["lines"] = np.log1p(reply.str.count("\n"))
    x["code"] = reply.str.count("```").clip(upper=6)
    x["items"] = np.log1p(reply.str.count(r"(?m)^\s*(?:[-*]|\d+[.)]) "))
    x["headings"] = np.log1p(reply.str.count(r"(?m)^#+ "))
    x["bold"] = np.log1p(reply.str.count(r"\*\*"))
    size = reply.str.len().clip(lower=1)
    x["digits"] = reply.str.count(r"\d") / size
    x["questions"] = reply.str.count("[?？]") / size
    def lexical(q, a):
        words = re.findall(r"\w+", a.casefold())
        keys = set(re.findall(r"\w+", q.casefold()))
        vocab = set(words)
        return len(vocab) / max(1, len(words)), len(keys & vocab) / max(1, len(keys))

    x["diversity"], x["coverage"] = zip(*map(lexical, prompt, reply))
    return x


def compare(df):
    return features(df.prompt, df.response_a) - features(df.prompt, df.response_b)


def mirrored(x, y):
    return pd.concat([x, -x], ignore_index=True), np.r_[y, 1 - y]


def linear():
    return make_pipeline(StandardScaler(), LogisticRegression(fit_intercept=False))


def trees():
    return HistGradientBoostingClassifier(max_leaf_nodes=15, max_iter=120,
                                          l2_regularization=2, random_state=SEED)


def predict(model, x):
    a = model.predict_proba(x)[:, 1]
    b = model.predict_proba(-x)[:, 1]
    return (a + 1 - b) / 2


def score(y, p):
    return {"accuracy": accuracy_score(y, p > 0.5), "log_loss": log_loss(y, p)}


def evaluate(x, y, fit, val):
    truth = y[val]
    base = np.full(len(val), y[fit].mean())
    results = {"prior": score(truth, base)}
    length = x.iloc[val].chars.to_numpy()
    results["longer"] = score(truth, np.where(length > 0, 0.6, 0.4))
    predictions = {}
    for label, block, model in [("length", x[["chars"]], linear()),
                                ("style", x, linear()), ("trees", x, trees())]:
        model.fit(*mirrored(block.iloc[fit], y[fit]))
        predictions[label] = predict(model, block.iloc[val])
    predictions["blend"] = (predictions["style"] + predictions["trees"]) / 2
    results.update({key: score(truth, p) for key, p in predictions.items()})
    return pd.DataFrame(results).T, predictions


def breakdown(languages, y, p):
    rows = pd.DataFrame({"language": languages, "correct": (p > 0.5) == y})
    summary = rows.groupby("language").correct.agg(["size", "mean"])
    return summary.sort_values("size", ascending=False).head(12)


def refit(name, x, y, test):
    if name == "prior":
        return np.full(len(test), y.mean())
    if name == "longer":
        return np.where(test.chars > 0, 0.6, 0.4)
    if name == "length":
        x, test = x[["chars"]], test[["chars"]]
    models = [linear(), trees()] if name == "blend" else [trees() if name == "trees" else linear()]
    return np.mean([predict(m.fit(*mirrored(x, y)), test) for m in models], axis=0)


def submit(test, p):
    sample = pd.read_csv(DATA / "sample_submission.csv")
    if not np.array_equal(test.id, sample.id) or not np.isfinite(p).all():
        raise ValueError("Invalid predictions or test order")
    sample["winner"] = np.where(p > 0.5, "model_a", "model_b")
    sample.to_csv("submission.csv", index=False)


def main():
    train, test = read_pairs("train"), read_pairs("test")
    validate(train)
    validate(test)
    fit, val = split_pairs(train)
    x, y = compare(train), train.winner.eq("model_a").to_numpy(dtype=int)
    results, preds = evaluate(x, y, fit, val)
    best = results.accuracy.idxmax()
    print(len(fit), len(val), best, results)
    results.to_csv("scores.csv", float_format="%.6f")
    report = breakdown(train.language.iloc[val].values, y[val], preds["blend"])
    report.to_csv("languages.csv", float_format="%.6f")
    submit(test, refit(best, x, y, compare(test)))


if __name__ == "__main__":
    main()
