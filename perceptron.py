import numpy as np
import matplotlib.pyplot as plt

# train_dataset: heigh(cm) weight(kg) lable: 0=thin 1=fat
raw_data = np.array(
    [
        [175, 71],  # thin
        [160, 63],  # fat
        [172, 69],  # thin
        [162, 65],  # fat
        [170, 66],  # thin
        [164, 67],  # fat
        [168, 64],  # thin
        [166, 69],  # fat
        [165, 62],  # thin
        [168, 72],  # fat
    ]
)

labels = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])

print("=" * 60)
print("原始数据")
print("=" * 60)

print(f"{'编号':6} {'身高(cm)':<10} {'体重(KG)':<10} {'标签'}")
print("-" * 60)

for i in range(len(raw_data)):
    label_str = "偏胖" if labels[i] == 1 else "偏瘦"
    print(f"    {i+1:<6} {raw_data[i][0]:<10} {raw_data[i][1]:<10} {label_str}")

x_min = raw_data.min(axis=0)
x_max = raw_data.max(axis=0)

X = (raw_data - x_min) / (x_max - x_min)
print("")

for i in range(len(X)):
    print(f"样本{i+1}: 身高={X[i][0]:.3f}, 体重={X[i][1]:.3f}, 标签={labels[i]} ")

print("")


class Perceptron:
    def __init__(self, learn_rate=1.0, n_iterations=100):
        self.learn_rate = learn_rate
        self.n_iterations = n_iterations
        self.weights = None
        self.bias = None
        self.errors_per_epoch = []

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0
        self.errors_per_epoch = []

        for epoch in range(self.n_iterations):
            errors = 0

            for idx in range(n_samples):
                x_i = X[idx]
                y_true = y[idx]

                z = np.dot(self.weights, x_i) + self.bias

                y_pred = 1 if z >= 0 else 0
                error = y_true - y_pred

                if error != 0:
                    self.weights += self.learn_rate * error * x_i
                    self.bias += self.learn_rate * error
                    errors += 1
                    print(
                        f"第{epoch+1}轮， 第{idx+1}个样本，更新权重：{self.weights}, 更新偏置：{self.bias}"
                    )

            self.errors_per_epoch.append(errors)

            if errors == 0:
                print(f"第{epoch+1}轮，错误数归零，训练收敛！")
                print("")
                break
        return self

    def predict(self, X):
        z = np.dot(X, self.weights) + self.bias

        return np.where(z >= 0, 1, 0)


model = Perceptron(learn_rate=0.5, n_iterations=100)
model.fit(X, labels)

preditions = model.predict(X)
for i in range(len(X)):
    true_label = "偏胖" if labels[i] == 1 else "偏瘦"
    predict_label = "偏胖" if preditions[i] == 1 else "偏瘦"
    staus = "✔" if preditions[i] == labels[i] else "✘"
    print(f"样本{i+1}: 真实={true_label}， 预测={predict_label}  {staus}")
print(
    f"\n最终参数：w1={model.weights[0]:.4f}, w2={model.weights[1]:.4f}, b={model.bias:.4f}"
)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ax = axes[0]

for i in range(len(X)):
    color = "blue" if labels[i] == 0 else "red"
    ax.scatter(X[i][0], X[i][1], color=color, s=120, edgecolors="black", zorder=5)

W1, W2, b = model.weights[0], model.weights[1], model.bias
if W2 != 0:
    x1_line = np.linspace(-0.2, 1.2, 100)
    x2_line = -(W1 * x1_line + b) / W2
    ax.plot(x1_line, x2_line, "g--", linewidth=2, label="Decision Boundary")


ax.set_xlabel("Height (normalized)")
ax.set_ylabel("Weight (normalized)")
ax.set_title("Perceptron Decision Boundary")
ax.legend()
ax.grid(True, alpha=0.3)
ax.set_xlim(-0.2, 1.2)


# 2
ax2 = axes[1]
ax2.plot(
    range(1, len(model.errors_per_epoch) + 1),
    model.errors_per_epoch,
    "b-o",
    linewidth=2,
)
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Number of Errors")
ax2.set_title("Training Errors per Epoch")
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("perceptron_result.png", dpi=150)
plt.show()
