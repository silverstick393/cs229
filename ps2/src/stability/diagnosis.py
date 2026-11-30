import util
import numpy as np
import matplotlib.pyplot as plt

Xa, Ya = util.load_csv('ds1_a.csv', add_intercept=False)
Xb, Yb = util.load_csv('ds1_b.csv', add_intercept=False)
noise = np.random.normal(0, 1, Xb.shape)
print("A 평균:", np.mean(Xa, axis=0))
print("A 분산:", np.var(Xa, axis=0))

print("B 평균:", np.mean(Xb, axis=0))
print("B 분산:", np.var(Xb, axis=0))


fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, X, y, title in [
    (axes[0], Xa, Ya, 'Dataset A'),
    (axes[1], Xb + noise, Yb, 'Dataset B')
]:
    ax.scatter(X[y == 0, 0], X[y == 0, 1], label='y=0')
    ax.scatter(X[y == 1, 0], X[y == 1, 1], label='y=1')
    ax.set_title(title)
    ax.set_xlabel('x1')
    ax.set_ylabel('x2')
    ax.legend()

plt.tight_layout()
plt.savefig("comparison_noise.png", dpi=150)
plt.close()