import numpy as np
from prettytable import PrettyTable
from sklearn.linear_model import Ridge



n = 5
alphas = [.1, 1, 10]
X = np.random.rand(n,n)
y = np.random.rand(n)

X_c = X - np.mean(X, axis=0)
y_c = y - np.mean(y)



scikitTable = PrettyTable(["alphas", "scikit intercept", "scikit coef", "scikit prediction" ])
myTable = PrettyTable(["alphas", "my intercept", "my coef", "my predictions"])

for alpha in alphas:
    model = Ridge(alpha=alpha, fit_intercept=True, solver="svd")
    model.fit(X, y)
    w_star = np.linalg.inv(X_c.T @ X_c + alpha *np.identity(n)) @ X_c.T @ y_c
    b_star = np.mean(y) - np.mean(X, axis=0) @ w_star
    scikitTable.add_row([alpha, model.intercept_, model.coef_,  model.predict(X), ])
    myTable.add_row([alpha, b_star, w_star, X@w_star+b_star])

print("Sci-Kit Results")
print(scikitTable)
print("My Results")
print(myTable)


