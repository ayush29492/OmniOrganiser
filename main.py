from sklearn.datasets import load_diabetes
from sklearn.neighbors import KNeighborsRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV

import matplotlib.pyplot as plt

x, y = load_diabetes(return_X_y=True)

print(load_diabetes().DESCR)

pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('model', KNeighborsRegressor(n_neighbors=10))
])

mod = GridSearchCV(estimator=pipe,
                   param_grid={
                   'model__n_neighbors': [1, 3, 5, 10, 15, 20, 25]
                 },
                   cv=3)

mod.fit(x, y)

print(mod.predict(x))