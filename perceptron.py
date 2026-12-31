import numpy as np
import matplotlib.pyplot as plt

# train_dataset: high(CM) weight(KG) label: 0=thin 1=fat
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
print("Raw Data")
print("=" * 60)

print(f"{'No':6} {'HIGH(CM)':<10} {'WEIGHT(KG)':<10} {'LABEL'}")
print("-" * 60)

for i in range(len(raw_data)):
    label_str = "FAT" if labels[i] == 1 else "THIN"
    print(f"    {i+1:<6} {raw_data[i][0]:<10} {raw_data[i][1]:<10} {label_str}")

x_min = raw_data.min(axis=0)
x_max = raw_data.max(axis=0)

X = (raw_data - x_min) / (x_max - x_min)
print("")

for i in range(len(X)):
    print(f"SAMPLE{i+1}: HIGH={X[i][0]:.3f}, WEIGHT={X[i][1]:.3f}, LABEL={labels[i]} ")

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
    true_label = "FAT" if labels[i] == 1 else "THIN"
    predict_label = "FAT" if preditions[i] == 1 else "THIN"
    staus = "✔" if preditions[i] == labels[i] else "✘"
    print(f"sample {i+1}: y={true_label}, ŷ={predict_label}  {staus}")
print(
    f"\nFinal Params: w1={model.weights[0]:.4f}, w2={model.weights[1]:.4f}, b={model.bias:.4f}"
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

'''
PS D:\temp\pytorch> python.exe .\perceptron.py
============================================================
Raw Data
============================================================
No     HIGH(CM)   WEIGHT(KG) LABEL
------------------------------------------------------------
    1      175        71         THIN
    2      160        63         FAT
    3      172        69         THIN
    4      162        65         FAT
    5      170        66         THIN
    6      164        67         FAT
    7      168        64         THIN
    8      166        69         FAT
    9      165        62         THIN
    10     168        72         FAT

SAMPLE1: HIGH=1.000, WEIGHT=0.900, LABEL=0 
SAMPLE2: HIGH=0.000, WEIGHT=0.100, LABEL=1 
SAMPLE3: HIGH=0.800, WEIGHT=0.700, LABEL=0 
SAMPLE4: HIGH=0.133, WEIGHT=0.300, LABEL=1 
SAMPLE5: HIGH=0.667, WEIGHT=0.400, LABEL=0 
SAMPLE6: HIGH=0.267, WEIGHT=0.500, LABEL=1 
SAMPLE7: HIGH=0.533, WEIGHT=0.200, LABEL=0 
SAMPLE8: HIGH=0.400, WEIGHT=0.700, LABEL=1 
SAMPLE9: HIGH=0.333, WEIGHT=0.000, LABEL=0 
SAMPLE10: HIGH=0.533, WEIGHT=1.000, LABEL=1 

第1轮， 第1个样本，更新权重：[-0.5  -0.45], 更新偏置：-0.5
第1轮， 第2个样本，更新权重：[-0.5 -0.4], 更新偏置：0.0
第1轮， 第4个样本，更新权重：[-0.43333333 -0.25      ], 更新偏置：0.5
第1轮， 第5个样本，更新权重：[-0.76666667 -0.45      ], 更新偏置：0.0
第1轮， 第6个样本，更新权重：[-0.63333333 -0.2       ], 更新偏置：0.5
第1轮， 第7个样本，更新权重：[-0.9 -0.3], 更新偏置：0.0
第1轮， 第8个样本，更新权重：[-0.7   0.05], 更新偏置：0.5
第1轮， 第9个样本，更新权重：[-0.86666667  0.05      ], 更新偏置：0.0
第1轮， 第10个样本，更新权重：[-0.6   0.55], 更新偏置：0.5
第2轮， 第1个样本，更新权重：[-1.1  0.1], 更新偏置：0.0
第2轮， 第4个样本，更新权重：[-1.03333333  0.25      ], 更新偏置：0.5
第2轮， 第9个样本，更新权重：[-1.2   0.25], 更新偏置：0.0
第2轮， 第10个样本，更新权重：[-0.93333333  0.75      ], 更新偏置：0.5
第3轮， 第1个样本，更新权重：[-1.43333333  0.3       ], 更新偏置：0.0
第3轮， 第4个样本，更新权重：[-1.36666667  0.45      ], 更新偏置：0.5
第3轮， 第9个样本，更新权重：[-1.53333333  0.45      ], 更新偏置：0.0
第3轮， 第10个样本，更新权重：[-1.26666667  0.95      ], 更新偏置：0.5
第4轮， 第1个样本，更新权重：[-1.76666667  0.5       ], 更新偏置：0.0
第4轮， 第4个样本，更新权重：[-1.7   0.65], 更新偏置：0.5
第5轮，错误数归零，训练收敛！

sample 1: y=THIN, ŷ=THIN  ✔
sample 2: y=FAT, ŷ=FAT  ✔
sample 3: y=THIN, ŷ=THIN  ✔
sample 4: y=FAT, ŷ=FAT  ✔
sample 5: y=THIN, ŷ=THIN  ✔
sample 6: y=FAT, ŷ=FAT  ✔
sample 7: y=THIN, ŷ=THIN  ✔
sample 8: y=FAT, ŷ=FAT  ✔
sample 9: y=THIN, ŷ=THIN  ✔
sample 10: y=FAT, ŷ=FAT  ✔

Final Params: w1=-1.7000, w2=0.6500, b=0.5000
PS D:\temp\pytorch> 
'''