from __future__ import annotations

import csv
import json
import math
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parents[1]
OUT_DIR = BASE_DIR / 'data'
DATA = OUT_DIR / 'safety_region_year_10y_model_ready.csv'
MODEL_OUT = OUT_DIR / 'safety_model.pkl'
PARAMS_OUT = OUT_DIR / 'safety_model_params.json'
METRICS_OUT = OUT_DIR / 'safety_model_metrics.json'
COEF_OUT = OUT_DIR / 'safety_model_coefficients.csv'
PRED_OUT = OUT_DIR / 'safety_model_rolling_predictions.csv'

BASE_FEATURES = [
    'crime_rate_per_100k',
    'serious_crime_rate_per_100k',
    'violent_crime_rate_per_100k',
    'theft_rate_per_100k',
    'resident_population',
    'convenience_store_count_lag1',
    'bar_count_lag1',
    'karaoke_count_lag1',
    'entertainment_business_count_lag1',
    'lodging_business_count_lag1',
    'night_business_count_lag1',
    'single_household_ratio',
    'elderly_ratio',
    'youth_ratio',
]
LOG_FEATURES = {
    'resident_population',
    'convenience_store_count_lag1',
    'bar_count_lag1',
    'karaoke_count_lag1',
    'entertainment_business_count_lag1',
    'lodging_business_count_lag1',
    'night_business_count_lag1',
}


def num(value: str) -> float:
    if value is None or value == '':
        return float('nan')
    try:
        return float(value)
    except ValueError:
        return float('nan')


# [데이터 로드] 학습 피처(14개)와 다음 해 범죄율 정답 불러오기
def load():
    with DATA.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    X, y, years, meta = [], [], [], []
    for row in rows:
        features = []
        for name in BASE_FEATURES:
            value = num(row.get(name, ''))
            if name in LOG_FEATURES and not math.isnan(value):
                value = math.log1p(max(0.0, value))
            features.append(value)
        X.append(features)
        y.append(num(row['next_year_crime_rate_per_100k']))
        years.append(int(row['year']))
        meta.append({'region_code': row.get('region_code', ''), 'region_name': row.get('region_name_standard') or row.get('region_key', ''), 'year': int(row['year'])})
    X_arr, y_arr, yr_arr = np.asarray(X, dtype=float), np.asarray(y, dtype=float), np.asarray(years)
    keep = ~np.isnan(y_arr)
    return X_arr[keep], y_arr[keep], yr_arr[keep], [m for m, k in zip(meta, keep) if k]


# [전처리] 결측값 중앙값 대체 + 결측 여부(0/1) 표시 + 표준화
class MedianIndicatorStandardizer:
    def __init__(self, scale: bool = True):
        self.scale = scale
        self.medians_: np.ndarray | None = None
        self.missing_cols_: np.ndarray | None = None
        self.means_: np.ndarray | None = None
        self.stds_: np.ndarray | None = None

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        nan_mask = np.isnan(X)
        self.medians_ = np.nanmedian(X, axis=0)
        self.medians_ = np.where(np.isnan(self.medians_), 0.0, self.medians_)
        self.missing_cols_ = np.where(nan_mask.any(axis=0))[0]
        X_imp = np.where(nan_mask, self.medians_, X)
        X_full = np.hstack([X_imp, nan_mask[:, self.missing_cols_].astype(float)]) if len(self.missing_cols_) > 0 else X_imp
        if self.scale:
            self.means_ = X_full.mean(axis=0)
            self.stds_ = np.where(X_full.std(axis=0) == 0.0, 1.0, X_full.std(axis=0))
            return (X_full - self.means_) / self.stds_
        return X_full

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.medians_ is not None and self.missing_cols_ is not None
        nan_mask = np.isnan(X)
        X_imp = np.where(nan_mask, self.medians_, X)
        X_full = np.hstack([X_imp, nan_mask[:, self.missing_cols_].astype(float)]) if len(self.missing_cols_) > 0 else X_imp
        if self.scale:
            assert self.means_ is not None and self.stds_ is not None
            return (X_full - self.means_) / self.stds_
        return X_full


# [선형 계열 3종] Ridge · ElasticNet · Huber 로버스트 회귀 모델
class LinearSafetyModel:
    def __init__(self, kind: str, alpha: float, l1_ratio: float = 0.0, max_iter: int = 5000, tol: float = 1e-6):
        self.kind = kind
        self.alpha = alpha
        self.l1_ratio = l1_ratio
        self.max_iter = max_iter
        self.tol = tol
        self.prep = MedianIndicatorStandardizer(scale=True)
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'LinearSafetyModel':
        Xs = self.prep.fit_transform(X)
        n, p = Xs.shape
        y_mean = float(y.mean())
        yc = y - y_mean
        if self.kind == 'ridge':
            A = Xs.T @ Xs + self.alpha * np.eye(p)
            self.coef_ = np.linalg.solve(A, Xs.T @ yc)
            self.intercept_ = y_mean
        elif self.kind == 'huber':
            # Robust IRLS with Huber loss + L2 penalty
            w = np.zeros(p, dtype=float)
            delta = float(np.percentile(np.abs(yc - np.median(yc)), 75) * 1.5 + 1e-6)
            for _ in range(30):
                resid = yc - Xs @ w
                abs_r = np.abs(resid)
                weights = np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-9))
                Xw = Xs * weights[:, None]
                A = Xw.T @ Xs + self.alpha * np.eye(p)
                w_new = np.linalg.solve(A, Xw.T @ yc)
                if np.max(np.abs(w_new - w)) < 1e-5:
                    w = w_new
                    break
                w = w_new
            self.coef_ = w
            self.intercept_ = y_mean
        else:
            w = np.zeros(p, dtype=float)
            l1_pen = self.alpha * self.l1_ratio * n
            l2_pen = self.alpha * (1.0 - self.l1_ratio) * n
            col_sq = (Xs ** 2).sum(axis=0) + l2_pen
            r = yc.copy()
            for _ in range(self.max_iter):
                max_diff = 0.0
                for j in range(p):
                    if col_sq[j] == 0.0:
                        continue
                    old_w = w[j]
                    r += Xs[:, j] * old_w
                    rho = float(Xs[:, j] @ r)
                    if rho > l1_pen:
                        new_w = (rho - l1_pen) / col_sq[j]
                    elif rho < -l1_pen:
                        new_w = (rho + l1_pen) / col_sq[j]
                    else:
                        new_w = 0.0
                    w[j] = new_w
                    r -= Xs[:, j] * new_w
                    diff = abs(new_w - old_w)
                    if diff > max_diff:
                        max_diff = diff
                if max_diff < self.tol:
                    break
            self.coef_ = w
            self.intercept_ = y_mean
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.coef_ is not None
        return self.prep.transform(X) @ self.coef_ + self.intercept_


@dataclass
# [트리 구조] 결정트리 분기 노드
class TreeNode:
    feature: int = -1
    threshold: float = 0.0
    value: float = 0.0
    left: 'TreeNode | None' = None
    right: 'TreeNode | None' = None


# [부스팅용 기본 트리] L2 규제(XGBoost 방식) 적용 회귀 트리
class SimpleRegTree:
    def __init__(self, max_depth: int = 3, min_samples_leaf: int = 10, l2: float = 1.0):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.l2 = l2
        self.root: TreeNode | None = None

    def _fit_node(self, X: np.ndarray, r: np.ndarray, depth: int) -> TreeNode:
        n = len(r)
        val = float(r.sum() / (n + self.l2))
        if depth >= self.max_depth or n < 2 * self.min_samples_leaf:
            return TreeNode(value=val)

        best_gain = 0.0
        best_feat = -1
        best_thr = 0.0
        total_sum = float(r.sum())
        parent_score = (total_sum ** 2) / (n + self.l2)

        for j in range(X.shape[1]):
            col = X[:, j]
            order = np.argsort(col)
            col_s = col[order]
            r_s = r[order]
            idx_cand = (
                np.unique(np.linspace(self.min_samples_leaf, n - self.min_samples_leaf, 20, dtype=int))
                if n > 40 else np.arange(self.min_samples_leaf, n - self.min_samples_leaf + 1)
            )
            prefix = np.cumsum(r_s)
            for k in idx_cand:
                if k <= 0 or k >= n or col_s[k - 1] == col_s[k]:
                    continue
                left_sum = float(prefix[k - 1])
                right_sum = total_sum - left_sum
                gain = (left_sum ** 2) / (k + self.l2) + (right_sum ** 2) / (n - k + self.l2) - parent_score
                if gain > best_gain:
                    best_gain = gain
                    best_feat = j
                    best_thr = 0.5 * float(col_s[k - 1] + col_s[k])

        if best_feat == -1:
            return TreeNode(value=val)
        left_mask = X[:, best_feat] <= best_thr
        return TreeNode(
            feature=best_feat,
            threshold=best_thr,
            value=val,
            left=self._fit_node(X[left_mask], r[left_mask], depth + 1),
            right=self._fit_node(X[~left_mask], r[~left_mask], depth + 1),
        )

    def fit(self, X: np.ndarray, r: np.ndarray) -> 'SimpleRegTree':
        self.root = self._fit_node(X, r, 0)
        return self

    def _pred_one(self, x: np.ndarray, node: TreeNode) -> float:
        while node.feature != -1:
            node = node.left if x[node.feature] <= node.threshold else node.right  # type: ignore[assignment]
        return node.value

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.root is not None
        return np.array([self._pred_one(x, self.root) for x in X], dtype=float)


# [부스팅 모델] 그래디언트 부스팅 (10개년 최종 1위)
class SimpleGradientBoosting:
    def __init__(self, n_estimators: int = 80, learning_rate: float = 0.05, max_depth: int = 3, l2: float = 1.0):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.l2 = l2
        self.prep = MedianIndicatorStandardizer(scale=False)
        self.init_val: float = 0.0
        self.trees: list[SimpleRegTree] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'SimpleGradientBoosting':
        Xp = self.prep.fit_transform(X)
        self.init_val = float(y.mean())
        pred = np.full(len(y), self.init_val, dtype=float)
        self.trees = []
        for _ in range(self.n_estimators):
            resid = y - pred
            tree = SimpleRegTree(max_depth=self.max_depth, l2=self.l2).fit(Xp, resid)
            pred += self.learning_rate * tree.predict(Xp)
            self.trees.append(tree)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xp = self.prep.transform(X)
        pred = np.full(len(Xp), self.init_val, dtype=float)
        for tree in self.trees:
            pred += self.learning_rate * tree.predict(Xp)
        return pred


# [배깅 모델] 랜덤포레스트 계열 (Bagged Trees)
class BaggedTreesModel:
    def __init__(self, n_trees: int = 25, max_depth: int = 4, seed: int = 42):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.seed = seed
        self.prep = MedianIndicatorStandardizer(scale=False)
        self.trees: list[SimpleRegTree] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'BaggedTreesModel':
        Xp = self.prep.fit_transform(X)
        rng = np.random.default_rng(self.seed)
        n = len(y)
        self.trees = []
        for _ in range(self.n_trees):
            idx = rng.integers(0, n, size=n)
            tree = SimpleRegTree(max_depth=self.max_depth, min_samples_leaf=8, l2=1.0).fit(Xp[idx], y[idx])
            self.trees.append(tree)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        Xp = self.prep.transform(X)
        preds = np.mean([t.predict(Xp) for t in self.trees], axis=0)
        return preds




# [거리 기반 모델] KNN 최근접 이웃 회귀
class KNNRegressorModel:
    def __init__(self, k: int = 5):
        self.k = k
        self.prep = MedianIndicatorStandardizer(scale=True)
        self.X_train: np.ndarray | None = None
        self.y_train: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'KNNRegressorModel':
        self.X_train = self.prep.fit_transform(X)
        self.y_train = y.astype(float)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.X_train is not None and self.y_train is not None
        Xq = self.prep.transform(X)
        dists = np.sqrt(((Xq[:, None, :] - self.X_train[None, :, :]) ** 2).sum(axis=2))
        k_eff = min(self.k, len(self.y_train))
        idx = np.argpartition(dists, k_eff - 1, axis=1)[:, :k_eff]
        d_k = np.take_along_axis(dists, idx, axis=1)
        w = 1.0 / np.maximum(d_k, 1e-6)
        return (w * self.y_train[idx]).sum(axis=1) / w.sum(axis=1)


# [차원축소 모델] PCA 주성분 압축 + Ridge 회귀 (4개년 1위)
class PCARidgeModel:
    def __init__(self, n_components: int = 5, alpha: float = 10.0):
        self.n_components = n_components
        self.alpha = alpha
        self.prep = MedianIndicatorStandardizer(scale=True)
        self.components_: np.ndarray | None = None
        self.coef_: np.ndarray | None = None
        self.intercept_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'PCARidgeModel':
        Xs = self.prep.fit_transform(X)
        _, _, vt = np.linalg.svd(Xs, full_matrices=False)
        k = min(self.n_components, vt.shape[0])
        self.components_ = vt[:k].T
        Z = Xs @ self.components_
        y_mean = float(y.mean())
        yc = y - y_mean
        self.coef_ = np.linalg.solve(Z.T @ Z + self.alpha * np.eye(k), Z.T @ yc)
        self.intercept_ = y_mean
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.components_ is not None and self.coef_ is not None
        Z = self.prep.transform(X) @ self.components_
        return Z @ self.coef_ + self.intercept_


def score(y_true, y_pred):
    diff = np.asarray(y_true) - np.asarray(y_pred)
    return {
        'mae': float(np.mean(np.abs(diff))),
        'rmse': float(math.sqrt(np.mean(diff ** 2))),
        'n': int(len(y_true)),
    }


# [시계열 검증] 과거 연도만 학습해 다음 해를 맞히는 롤링 검증
def rolling_evaluate(name, factory, X, y, years):
    predictions, per_year = [], []
    for validation_year in [2018, 2019, 2020, 2021, 2022, 2023, 2024]:
        train_mask = years < validation_year
        valid_mask = years == validation_year
        if not train_mask.any() or not valid_mask.any():
            continue
        model = factory()
        model.fit(X[train_mask], y[train_mask])
        pred = model.predict(X[valid_mask])
        predictions.extend((validation_year, truth, estimate) for truth, estimate in zip(y[valid_mask], pred))
        metrics = score(y[valid_mask], pred)
        metrics['validation_year'] = validation_year
        per_year.append(metrics)
    all_true = [x[1] for x in predictions]
    all_pred = [x[2] for x in predictions]
    overall = score(all_true, all_pred) if all_true else {'mae': None, 'rmse': None, 'n': 0}
    return {'name': name, 'overall': overall, 'per_year': per_year}, predictions


# [비교 기준선] 작년 범죄율을 그대로 내년 예측값으로 쓰는 기준선
def persistence_evaluate(X, y, years):
    predictions, per_year = [], []
    for validation_year in [2018, 2019, 2020, 2021, 2022, 2023, 2024]:
        valid_mask = years == validation_year
        if not valid_mask.any():
            continue
        truth = y[valid_mask]
        estimate = X[valid_mask, 0]
        predictions.extend((validation_year, actual, predicted) for actual, predicted in zip(truth, estimate))
        metrics = score(truth, estimate)
        metrics['validation_year'] = validation_year
        per_year.append(metrics)
    all_true = [item[1] for item in predictions]
    all_pred = [item[2] for item in predictions]
    return {
        'name': 'persistence_baseline',
        'overall': score(all_true, all_pred) if all_true else {'mae': None, 'rmse': None, 'n': 0},
        'per_year': per_year,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    X, y, years, meta = load()
    candidates = {}
    factories = {}

    for alpha in [0.01, 0.1, 1.0, 5.0, 10.0, 25.0, 50.0, 100.0, 500.0, 1000.0]:
        name = f'Ridge_alpha_{alpha:g}'
        factories[name] = lambda alpha=alpha: LinearSafetyModel('ridge', alpha)

    for alpha in [0.001, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0]:
        for l1 in [0.1, 0.3, 0.5, 0.7, 0.9]:
            name = f'ElasticNet_alpha_{alpha:g}_l1_{l1:g}'
            factories[name] = lambda alpha=alpha, l1=l1: LinearSafetyModel('elastic', alpha, l1)

    for alpha in [1.0, 10.0, 50.0, 100.0]:
        name = f'HuberRobust_alpha_{alpha:g}'
        factories[name] = lambda alpha=alpha: LinearSafetyModel('huber', alpha)

    for n_est in [50, 100, 150]:
        for lr in [0.03, 0.05]:
            for depth in [2, 3]:
                name = f'GradBoost_n{n_est}_lr{lr:g}_d{depth}'
                factories[name] = lambda n_est=n_est, lr=lr, depth=depth: SimpleGradientBoosting(n_est, lr, depth)

    for n_trees in [25, 50]:
        for depth in [3, 4]:
            name = f'BaggedTrees_n{n_trees}_d{depth}'
            factories[name] = lambda n_trees=n_trees, depth=depth: BaggedTreesModel(n_trees, depth)

    for k in [3, 5, 10, 15]:
        name = f'KNN_k{k}'
        factories[name] = lambda k=k: KNNRegressorModel(k)

    for n_comp in [3, 5, 8]:
        for alpha in [1.0, 10.0]:
            name = f'PCA_{n_comp}_Ridge_{alpha:g}'
            factories[name] = lambda n_comp=n_comp, alpha=alpha: PCARidgeModel(n_comp, alpha)

    for name, factory in factories.items():
        result, _ = rolling_evaluate(name, factory, X, y, years)
        candidates[name] = result

    baseline = persistence_evaluate(X, y, years)

    ranked = sorted(
        ((name, result['overall']['mae']) for name, result in candidates.items() if result['overall']['mae'] is not None),
        key=lambda x: x[1],
    )
    best_name = ranked[0][0]
    linear_rank = next((item for item in ranked if item[0].startswith(('Ridge_', 'ElasticNet_', 'HuberRobust_'))), None)
    if linear_rank and linear_rank[1] <= ranked[0][1] * 1.01:
        best_name = linear_rank[0]

    final_model = factories[best_name]()
    final_model.fit(X, y)
    with MODEL_OUT.open('wb') as f:
        pickle.dump({'model': final_model, 'feature_names': BASE_FEATURES, 'log_features': sorted(LOG_FEATURES), 'model_name': best_name}, f)

    if isinstance(final_model, LinearSafetyModel):
        params_payload = {
            'model_name': best_name,
            'feature_names': BASE_FEATURES,
            'log_features': sorted(LOG_FEATURES),
            'medians': final_model.prep.medians_.tolist(),
            'missing_cols': final_model.prep.missing_cols_.tolist(),
            'means': final_model.prep.means_.tolist(),
            'stds': final_model.prep.stds_.tolist(),
            'coefficients': final_model.coef_.tolist(),
            'intercept': float(final_model.intercept_),
        }
        PARAMS_OUT.write_text(json.dumps(params_payload, ensure_ascii=False, indent=2), encoding='utf-8')

    chosen_result, _ = rolling_evaluate(best_name, factories[best_name], X, y, years)
    chosen_pred_rows = []
    for validation_year in [2018, 2019, 2020, 2021, 2022, 2023, 2024]:
        train_mask = years < validation_year
        valid_mask = years == validation_year
        model = factories[best_name]()
        model.fit(X[train_mask], y[train_mask])
        preds = model.predict(X[valid_mask])
        valid_indices = np.where(valid_mask)[0]
        for idx, pred in zip(valid_indices, preds):
            chosen_pred_rows.append({**meta[idx], 'actual_next_year_crime_rate_per_100k': y[idx], 'predicted_next_year_crime_rate_per_100k': float(pred), 'absolute_error': abs(float(y[idx] - pred))})
    with PRED_OUT.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(chosen_pred_rows[0].keys()))
        writer.writeheader()
        writer.writerows(chosen_pred_rows)

    if isinstance(final_model, LinearSafetyModel) and final_model.coef_ is not None:
        with COEF_OUT.open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=['feature', 'coefficient'])
            writer.writeheader()
            for feature, coefficient in zip(BASE_FEATURES, final_model.coef_[:len(BASE_FEATURES)]):
                writer.writerow({'feature': feature, 'coefficient': float(coefficient)})

    metrics = {
        'data': {
            'source': str(DATA.name), 'rows': int(len(y)), 'features': BASE_FEATURES,
            'log_transformed_features': sorted(LOG_FEATURES),
            'years': sorted(set(int(x) for x in years)),
            'population_2021_reference': '2021-12-31',
            'current_snapshot_features_excluded': True,
        },
        'validation': {'method': 'rolling time split', 'validation_years': [2018, 2019, 2020, 2021, 2022, 2023, 2024], 'target': 'next_year_crime_rate_per_100k', 'candidates_evaluated': len(candidates)},
        'selected_model': best_name,
        'selected_model_result': chosen_result,
        'ranked_models': [{'name': name, 'rolling_mae': mae, 'rolling_rmse': candidates[name]['overall']['rmse']} for name, mae in ranked],
        'all_results': candidates,
        'baseline_persistence': baseline,
        'deployment_recommendation': {
            'model': 'persistence_baseline' if baseline['overall']['mae'] < chosen_result['overall']['mae'] else best_name,
            'reason': 'rolling validation MAE가 선택 모델보다 낮아 기준선을 운영 권고' if baseline['overall']['mae'] < chosen_result['overall']['mae'] else 'rolling validation MAE가 기준선보다 낮아 선택 모델을 운영 후보로 권고',
            'baseline_mae': baseline['overall']['mae'],
            'selected_model_mae': chosen_result['overall']['mae'],
        },
        'artifacts': {'model': MODEL_OUT.name, 'params': PARAMS_OUT.name if PARAMS_OUT.exists() else None, 'predictions': PRED_OUT.name, 'coefficients': COEF_OUT.name if COEF_OUT.exists() else None},
        'warnings': [
            '2016~2025년 10년 치 시·군·구 데이터(2016~2024 입력 전이, 7개년 롤링 검증)로 학습·평가했다.',
            '2026년 최신 CCTV·시설 스냅샷은 미래정보 누수 방지를 위해 학습에서 제외했다.',
        ],
    }
    METRICS_OUT.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({
        'candidates_evaluated': len(candidates),
        'selected_model': best_name,
        'selected_result': chosen_result['overall'],
        'baseline_persistence': baseline['overall'],
        'top5': metrics['ranked_models'][:5],
        'deployment_recommendation': metrics['deployment_recommendation'],
    }, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
