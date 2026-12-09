import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.neural_network import MLPClassifier


# Шаг 1. Один нейрон
x = np.array([3.0, 2.0])
w = np.array([0.5, -1.0])
b = 0.25

z = x @ w + b
print("Нейрон:", "z =", z, "ReLU =", max(0, z))

# Задание 1: изменяем смещение и затем возвращаем исходное
b = 1.0
z = x @ w + b
print("Задание 1:", "z =", z, "ReLU =", max(0, z))
b = 0.25


# Шаг 2. Обучение одного веса
x = np.array([1.0, 2.0, 3.0, 4.0])
y = 2 * x


def train_weight(lr, epochs=30):
    weight = 0.0
    history = []

    for _ in range(epochs):
        pred = weight * x
        error = pred - y
        loss = np.mean(error ** 2)
        history.append(loss)

        grad = 2 * np.mean(error * x)
        weight -= lr * grad

    return weight, history


weight, history = train_weight(0.05)
print("Стартовый пример:", "вес =", round(weight, 4),
      "loss =", history[0], "->", history[-1])

# Задание 2: каждый запуск начинается с веса 0
for lr in (0.01, 0.05, 0.15):
    weight, history = train_weight(lr)
    print(f"lr={lr}: вес={weight:.4f}, "
          f"loss={history[0]:.6f} -> {history[-1]:.6f}")

    filename = f"loss_lr_{str(lr).replace('.', '_')}.png"
    plt.plot(history, marker=".")
    plt.xlabel("Epoch")
    plt.ylabel("MSE")
    plt.title(f"Learning rate = {lr}")
    plt.tight_layout()
    plt.savefig(filename, dpi=140)
    plt.close()
    print("График сохранён:", filename)


# Задание 3. XOR: сравниваем размер слоя и alpha
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
xor_y = np.array([0, 1, 1, 0])

for size, alpha in ((2, 0.0001), (8, 0.0001), (8, 0.1)):
    net = MLPClassifier(
        hidden_layer_sizes=(size,),
        activation="tanh",
        solver="lbfgs",
        max_iter=1000,
        random_state=42,
        alpha=alpha,
    )
    net.fit(X, xor_y)

    print(
        f"XOR: нейронов={size}, alpha={alpha}, "
        f"ответы={net.predict(X)}, "
        f"формы весов={[a.shape for a in net.coefs_]}"
    )


# Мини-челлендж: граничная скорость обучения
boundary_lr = 2 / 15
weight, history = train_weight(boundary_lr)
print(
    f"Граничный lr={boundary_lr:.6f}: "
    f"вес={weight:.4f}, loss={history[0]:.4f} -> {history[-1]:.4f}"
)
