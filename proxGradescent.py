
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import Lasso, LinearRegression

# ==========================================
# 0. Dataset Setup (Do not alter)
# ==========================================
rng = np.random.default_rng(42)
n, d = 200, 20
X = rng.normal(size=(n, d))
w_true = np.zeros(d)
w_true[:5] = [2.0, -1.5, 0.5, 3.0, -2.0]
y = X @ w_true + 0.1 * rng.normal(size=n)

# Global Lipschitz setup
L = (np.linalg.norm(X, ord=2) ** 2) / n
eta = 1.0 / L
max_iter = 10000
tol = 1e-8

def grad_f(w):
    return (X.T @ (X @ w - y)) / n

def smooth_loss(w):
    return np.sum((X @ w - y)**2) / (2 * n)

# ==========================================
# Problem 1: Lasso via ProxGD
# ==========================================
def soft_threshold(v, threshold):
    return np.sign(v) * np.maximum(0, np.abs(v) - threshold)

def run_lasso_proxgd(lam):
    w = np.zeros(d)
    obj_history = []
    
    for k in range(max_iter):
        obj = smooth_loss(w) + lam * np.sum(np.abs(w))
        obj_history.append(obj)
        
        w_next = soft_threshold(w - eta * grad_f(w), lam * eta)
        
        # Stopping criteria: L * ||w_{k+1} - w_k||_inf <= 10^-8
        if L * np.max(np.abs(w_next - w)) <= tol:
            w = w_next
            break
        w = w_next
        
    # Append final objective
    obj_history.append(smooth_loss(w) + lam * np.sum(np.abs(w)))
    return w, k + 1, obj_history, (k+1 < max_iter)

# ==========================================
# Problem 2: Nonnegative Least Squares (NNLS)
# ==========================================
def run_nnls_projgd():
    w = np.zeros(d)
    obj_history = []
    
    for k in range(max_iter):
        obj_history.append(smooth_loss(w))
        
        v = w - eta * grad_f(w)
        w_next = np.maximum(0, v) # Projection onto R_+^d
        
        if L * np.max(np.abs(w_next - w)) <= tol:
            w = w_next
            break
        w = w_next
        
    obj_history.append(smooth_loss(w))
    return w, k + 1, obj_history, (k+1 < max_iter)

# ==========================================
# Execution & Verification
# ==========================================
lams = [0.01, 0.1, 1.0]
lasso_results = {}

plt.figure(figsize=(12, 5))

# --- Lasso ---
plt.subplot(1, 2, 1)
print("=== Problem 1: Lasso Verification ===")
print(f"{'Lambda':<8} | {'Iter':<6} | {'Tol Reached':<12} | {'Coef Error (L_inf)':<20} | {'Obj Diff':<20}")
print("-" * 75)

for lam in lams:
    w_pg, iters, hist, reached = run_lasso_proxgd(lam)
    
    # Sklearn Reference
    ref = Lasso(alpha=lam, fit_intercept=False, tol=1e-12, max_iter=100000)
    ref.fit(X, y)
    w_ref = ref.coef_
    
    obj_pg = smooth_loss(w_pg) + lam * np.sum(np.abs(w_pg))
    obj_ref = smooth_loss(w_ref) + lam * np.sum(np.abs(w_ref))
    
    coef_err = np.max(np.abs(w_pg - w_ref))
    obj_diff = np.abs(obj_pg - obj_ref)
    
    print(f"{lam:<8} | {iters:<6} | {str(reached):<12} | {coef_err:<20.4e} | {obj_diff:<20.4e}")
    plt.plot(hist, label=f'λ={lam}')

plt.title('Lasso: Objective vs Iterations')
plt.xlabel('Iteration')
plt.ylabel('Objective F_λ(w)')
plt.yscale('log')
plt.legend()

# --- NNLS ---
plt.subplot(1, 2, 2)
print("\n=== Problem 2: NNLS Verification ===")
w_nn, iters_nn, hist_nn, reached_nn = run_nnls_projgd()

ref_nn = LinearRegression(fit_intercept=False, positive=True)
ref_nn.fit(X, y)
w_ref_nn = ref_nn.coef_

obj_nn = smooth_loss(w_nn)
obj_ref_nn = smooth_loss(w_ref_nn)
coef_err_nn = np.max(np.abs(w_nn - w_ref_nn))
obj_diff_nn = np.abs(obj_nn - obj_ref_nn)
min_coef = np.min(w_nn)

print(f"{'Iter':<6} | {'Tol Reached':<12} | {'Coef Error (L_inf)':<20} | {'Obj Diff':<20} | {'Min Coef'}")
print("-" * 85)
print(f"{iters_nn:<6} | {str(reached_nn):<12} | {coef_err_nn:<20.4e} | {obj_diff_nn:<20.4e} | {min_coef:.4e}")

plt.plot(hist_nn, color='purple', label='ProjGD NNLS')
plt.title('NNLS: Objective vs Iterations')
plt.xlabel('Iteration')
plt.ylabel('Objective f(w)')
plt.yscale('log')
plt.legend()
plt.tight_layout()
plt.show()

# --- Unconstrained OLS + Clipping vs NNLS ---
ols = LinearRegression(fit_intercept=False)
ols.fit(X, y)
w_ols_clipped = np.maximum(0, ols.coef_)
clipped_err = np.max(np.abs(w_ols_clipped - w_ref_nn))

print("\n=== Problem 2.4: Clipped OLS vs NNLS ===")
print(f"Max coefficient difference between Clipped OLS and True NNLS: {clipped_err:.4e}")
