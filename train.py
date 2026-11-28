from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, cross_val_score, train_test_split


# train.py 파일이 있는 위치의 data 폴더에서 CSV 파일을 읽습니다.
data_path = Path(__file__).parent / "data" / "memory_data.csv"
data = pd.read_csv(data_path)

# retention_rate를 예측할 값으로, 나머지 열을 입력 특성으로 지정합니다.
target_column = "retention_rate"
if target_column not in data.columns:
    raise ValueError(f"CSV 파일에서 '{target_column}' 열을 찾을 수 없습니다.")

X = data.drop(columns=[target_column])
y = data[target_column]

# 전체 데이터의 20%는 최종 테스트용으로 남겨 둡니다.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 같은 학습 데이터와 교차 검증을 사용해 세 가지 모델의 성능을 비교합니다.
models = {
    "LinearRegression": LinearRegression(),
    "RandomForestRegressor": RandomForestRegressor(random_state=42),
    "GradientBoostingRegressor": GradientBoostingRegressor(random_state=42),
}
model_labels = {
    "LinearRegression": "선형 회귀",
    "RandomForestRegressor": "랜덤 포레스트 회귀",
    "GradientBoostingRegressor": "그래디언트 부스팅 회귀",
}

cv_rmse_scores = {}
print("모델 성능 비교 (3겹 교차 검증 RMSE, 낮을수록 좋음)")
for model_name, model in models.items():
    # scikit-learn이 반환하는 음수 MSE를 양수 RMSE로 변환합니다.
    negative_mse_scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=3,
        scoring="neg_mean_squared_error",
    )
    mean_rmse = np.sqrt(-negative_mse_scores).mean()
    cv_rmse_scores[model_name] = mean_rmse
    print(f"{model_labels[model_name]}: RMSE = {mean_rmse:.2f}")

# 교차 검증 RMSE가 가장 낮은 모델을 튜닝 대상으로 선택합니다.
best_model_name = min(cv_rmse_scores, key=cv_rmse_scores.get)
print(f"\n하이퍼파라미터를 튜닝할 모델: {model_labels[best_model_name]}")

# 각 모델에서 탐색할 하이퍼파라미터 후보를 지정합니다.
parameter_grids = {
    "LinearRegression": {
        "fit_intercept": [True, False],
    },
    "RandomForestRegressor": {
        "n_estimators": [100, 200],
        "max_depth": [None, 3, 5],
        "min_samples_leaf": [1, 2],
    },
    "GradientBoostingRegressor": {
        "n_estimators": [50, 100],
        "learning_rate": [0.03, 0.1],
        "max_depth": [1, 2, 3],
    },
}

# GridSearchCV로 선택된 모델의 최적 하이퍼파라미터를 찾습니다.
grid_search = GridSearchCV(
    estimator=models[best_model_name],
    param_grid=parameter_grids[best_model_name],
    cv=3,
    scoring="neg_mean_squared_error",
)
grid_search.fit(X_train, y_train)
best_model = grid_search.best_estimator_

print(f"최적 하이퍼파라미터: {grid_search.best_params_}")

# 최종 모델을 저장해 나중에 다시 불러올 수 있도록 합니다.
joblib.dump(best_model, "model.joblib")
print("모델을 model.joblib 파일로 저장했습니다.")

# 테스트 데이터는 최종 모델의 성능을 평가할 때만 사용합니다.
y_pred = best_model.predict(X_test)
test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
test_r2 = r2_score(y_test, y_pred)
print(f"테스트 RMSE: {test_rmse:.2f}")
print(f"테스트 R²: {test_r2:.2f}")