#!/usr/bin/env python3
]
# Fit all and compute training scores to standardize per-model
train_scores = []
for m in self.members:
m.estimator.fit(X)
s = self._score(m.estimator, X)
train_scores.append(s)
S = np.column_stack(train_scores)
self._means = S.mean(axis=0)
self._stds = S.std(axis=0) + 1e-12
return self


def _score(self, est, X):
# Prefer decision_function; fall back to score_samples
if hasattr(est, "decision_function"):
return est.decision_function(X)
elif hasattr(est, "score_samples"):
return est.score_samples(X)
else:
raise AttributeError(f"Estimator {type(est)} lacks decision_function/score_samples")


def decision_function(self, X):
X = np.asarray(X)
cols = []
for i, m in enumerate(self.members):
s = self._score(m.estimator, X)
z = (s - self._means[i]) / self._stds[i] # standardize per model
cols.append(z)
Z = np.column_stack(cols)
return Z.mean(axis=1) # ensemble score


def predict(self, X):
# threshold at 0.0 in standardized space
s = self.decision_function(X)
return np.where(s >= 0.0, 1, -1)


# ------------------------------- Main --------------------------------


def main():
ap = argparse.ArgumentParser()
ap.add_argument("--n-normal", type=int, default=4000)
ap.add_argument("--n-anom", type=int, default=120)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--contamination", type=float, default=0.03)
args = ap.parse_args()


X = make_data(args.n_normal, args.n_anom, args.seed)


pipe = Pipeline([
("feat", FeatureMaker()),
("scale", RobustScaler()),
("ens", EnsembleOutlier(contamination=args.contamination, random_state=args.seed)),
])
pipe.fit(X)


joblib.dump(pipe, "model.joblib")
print("Saved model.joblib (ensemble pipeline)")


if __name__ == "__main__":
main()