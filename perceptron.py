import numpy as np
import matplotlib.pyplot as plt

# train_dataset: High(CM) Weight(KG) label: 0=thin 1=fat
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

print(f"{'No':6} {'High(CM)':<10} {'Weight(KG)':<10} {'Label'}")
print("-" * 60)

for i in range(len(raw_data)):
    label_str = "Fat" if labels[i] == 1 else "Thin"
    print(f"    {i+1:<6} {raw_data[i][0]:<10} {raw_data[i][1]:<10} {label_str}")

x_min = raw_data.min(axis=0)
x_max = raw_data.max(axis=0)

X = (raw_data - x_min) / (x_max - x_min)
print("")

for i in range(len(X)):
    print(f"sample {i+1}: High={X[i][0]:.3f}, Weight={X[i][1]:.3f}, Label={labels[i]} ")

print("")


class Perceptron:
    def __init__(self, learn_rate=1.0, n_iterations=100):
        self.learn_rate = learn_rate
        self.n_iterations = n_iterations
        self.Weights = None
        self.bias = None
        self.errors_per_epoch = []

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.Weights = np.zeros(n_features)
        self.bias = 0
        self.errors_per_epoch = []

        for epoch in range(self.n_iterations):
            errors = 0

            for idx in range(n_samples):
                x_i = X[idx]
                y_true = y[idx]

                z = np.dot(self.Weights, x_i) + self.bias

                y_pred = 1 if z >= 0 else 0
                error = y_true - y_pred

                if error != 0:
                    self.Weights += self.learn_rate * error * x_i
                    self.bias += self.learn_rate * error
                    errors += 1
                    print(
                        f"epoch {epoch+1}, sample {idx+1}, updata params: {self.Weights}, bias = {self.bias}"
                    )

            self.errors_per_epoch.append(errors)

            if errors == 0:
                print(f"epoch {epoch+1}, 错误数归零，训练收敛！")
                print("")
                break
        return self

    def predict(self, X):
        z = np.dot(X, self.Weights) + self.bias

        return np.where(z >= 0, 1, 0)


model = Perceptron(learn_rate=0.5, n_iterations=100)
model.fit(X, labels)

preditions = model.predict(X)
for i in range(len(X)):
    true_label = "Fat" if labels[i] == 1 else "Thin"
    predict_label = "Fat" if preditions[i] == 1 else "Thin"
    staus = "✔" if preditions[i] == labels[i] else "✘"
    print(f"sample {i+1}: y={true_label}, ŷ={predict_label}  {staus}")
print(
    f"\nFinal Params: w1={model.Weights[0]:.4f}, w2={model.Weights[1]:.4f}, b={model.bias:.4f}"
)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
ax = axes[0]

for i in range(len(X)):
    color = "blue" if labels[i] == 0 else "red"
    ax.scatter(X[i][0], X[i][1], color=color, s=120, edgecolors="black", zorder=5)

W1, W2, b = model.Weights[0], model.Weights[1], model.bias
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
plt.savefig("perceptron.png", dpi=150)
plt.show()

'''
PS D:\temp\pytorch> 
PS D:\temp\pytorch> python.exe .\perceptron.py
============================================================
Raw Data
============================================================
No     High(CM)   Weight(KG) Label
------------------------------------------------------------
    1      175        71         Thin
    2      160        63         Fat
    3      172        69         Thin
    4      162        65         Fat
    5      170        66         Thin
    6      164        67         Fat
    7      168        64         Thin
    8      166        69         Fat
    9      165        62         Thin
    10     168        72         Fat

sample 1: High=1.000, Weight=0.900, Label=0 
sample 2: High=0.000, Weight=0.100, Label=1 
sample 3: High=0.800, Weight=0.700, Label=0 
sample 4: High=0.133, Weight=0.300, Label=1 
sample 5: High=0.667, Weight=0.400, Label=0 
sample 6: High=0.267, Weight=0.500, Label=1 
sample 7: High=0.533, Weight=0.200, Label=0 
sample 8: High=0.400, Weight=0.700, Label=1 
sample 9: High=0.333, Weight=0.000, Label=0 
sample 10: High=0.533, Weight=1.000, Label=1 

epoch 1, sample 1, updata params: [-0.5  -0.45], bias = -0.5
epoch 1, sample 2, updata params: [-0.5 -0.4], bias = 0.0
epoch 1, sample 4, updata params: [-0.43333333 -0.25      ], bias = 0.5
epoch 1, sample 5, updata params: [-0.76666667 -0.45      ], bias = 0.0
epoch 1, sample 6, updata params: [-0.63333333 -0.2       ], bias = 0.5
epoch 1, sample 7, updata params: [-0.9 -0.3], bias = 0.0
epoch 1, sample 8, updata params: [-0.7   0.05], bias = 0.5
epoch 1, sample 9, updata params: [-0.86666667  0.05      ], bias = 0.0
epoch 1, sample 10, updata params: [-0.6   0.55], bias = 0.5
epoch 2, sample 1, updata params: [-1.1  0.1], bias = 0.0
epoch 2, sample 4, updata params: [-1.03333333  0.25      ], bias = 0.5
epoch 2, sample 9, updata params: [-1.2   0.25], bias = 0.0
epoch 2, sample 10, updata params: [-0.93333333  0.75      ], bias = 0.5
epoch 3, sample 1, updata params: [-1.43333333  0.3       ], bias = 0.0
epoch 3, sample 4, updata params: [-1.36666667  0.45      ], bias = 0.5
epoch 3, sample 9, updata params: [-1.53333333  0.45      ], bias = 0.0
epoch 3, sample 10, updata params: [-1.26666667  0.95      ], bias = 0.5
epoch 4, sample 1, updata params: [-1.76666667  0.5       ], bias = 0.0
epoch 4, sample 4, updata params: [-1.7   0.65], bias = 0.5
epoch 5, 错误数归零，训练收敛！

sample 1: y=Thin, ŷ=Thin  ✔
sample 2: y=Fat, ŷ=Fat  ✔
sample 3: y=Thin, ŷ=Thin  ✔
sample 4: y=Fat, ŷ=Fat  ✔
sample 5: y=Thin, ŷ=Thin  ✔
sample 6: y=Fat, ŷ=Fat  ✔
sample 7: y=Thin, ŷ=Thin  ✔
sample 8: y=Fat, ŷ=Fat  ✔
sample 9: y=Thin, ŷ=Thin  ✔
sample 10: y=Fat, ŷ=Fat  ✔

Final Params: w1=-1.7000, w2=0.6500, b=0.5000
PS D:\temp\pytorch> 
'''
