import numpy as np
import matplotlib.pyplot as plt

A = np.array([[1, 2, 4], [1, 3, 5], [1, 7, 7], [1, 8, 9]])
y = np.array([1, 2, 3, 4])
beta = np.zeros(3)

# Precompute matrices and constants
AtA = A.T @ A
Aty = A.T @ y
L0 = np.max(np.linalg.eigvalsh(AtA))
eta0 = 1 / L0
beta_star = np.linalg.solve(AtA, Aty)
f_star = 0.5 * np.sum((y - A @ beta_star)**2)

def f(b):
    return 0.5 * np.sum((y - A @ b)**2)

# Run Gradient Descent
history = []
for k in range(35000):
    val = f(beta)
    if val - f_star < 1e-10:
        break
    history.append(np.log10(val - f_star))
    grad = AtA @ beta - Aty
    beta = beta - eta0 * grad

plt.figure(figsize=(8, 5))
plt.plot(history, label=r'$\lambda = 0$')
plt.xlabel('Iteration Number ($k$)')
plt.ylabel(r'$\log_{10}(f(\beta^{(k)}) - f(\beta^*))$')
plt.title('Least Squares Gradient Descent Convergence')
plt.grid(True)
plt.show()



lambdas = [0.1, 1, 10, 100, 200]
histories = {0: history} # Include lambda=0 from Part 2

for lam in lambdas:
    H = AtA + lam * np.eye(3)
    L_lam = np.max(np.linalg.eigvalsh(H))
    eta_lam = 1 / L_lam
    beta_star_lam = np.linalg.solve(H, Aty)

    def f_lam(b, l=lam):
        return 0.5 * np.sum((y - A @ b)**2) + (l / 2) * np.sum(b**2)

    f_star_lam = f_lam(beta_star_lam)
    beta = np.zeros(3)
    hist = []

    for k in range(35000):
        val = f_lam(beta)
        if val - f_star_lam < 1e-10:
            break
        hist.append(np.log10(val - f_star_lam))
        grad = H @ beta - Aty
        beta = beta - eta_lam * grad
    histories[lam] = hist

# Plot 1: Full convergence
plt.figure(figsize=(10, 6))
for lam, hist in histories.items():
    plt.plot(hist, label=f'$\lambda = {lam}$')
plt.xlabel('Iteration Number ($k$)')
plt.ylabel(r'$\log_{10}(f_\lambda(\beta^{(k)}) - f_\lambda(\beta^*_\lambda))$')
plt.legend()
plt.title('Convergence for all $\lambda$')
plt.grid(True)
plt.show()

# Plot 2: First 500 iterations
plt.figure(figsize=(10, 6))
for lam, hist in histories.items():
    plt.plot(hist[:500], label=f'$\lambda = {lam}$')
plt.xlabel('Iteration Number ($k$)')
plt.ylabel(r'$\log_{10}(f_\lambda(\beta^{(k)}) - f_\lambda(\beta^*_\lambda))$')
plt.legend()
plt.title('Convergence (First 500 Iterations)')
plt.grid(True)
plt.show()
