from catboost import CatBoostRegressor, Pool
import pandas as pd
import numpy as np

# Sample survival data
data = {
    'Feature1': np.random.rand(100),
    'Feature2': np.random.choice([0, 1], size=100),
    'SurvivalTime': np.random.exponential(scale=10, size=100),
    'Censored': np.random.choice([0, 1], size=100)
}
df = pd.DataFrame(data)

X = df[['Feature1', 'Feature2']]
y = df[['SurvivalTime', 'Censored']]

train_pool = Pool(X, label=y)

# AFT Model
model = CatBoostRegressor(
    loss_function='AFT',
    aft_loss_params={'distribution': 'log-logistic', 'sigma': 1.0},
    iterations=100,
    verbose=10
)

model.fit(train_pool)
