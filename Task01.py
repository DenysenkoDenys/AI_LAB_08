import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)
X_train = np.random.rand(1000, 1).astype(np.float32)
y_train = 2 * X_train + 1 + np.random.normal(0, 0.2, (1000, 1))

linear_model = tf.keras.Sequential([
    tf.keras.Input(shape=(1,)),
    tf.keras.layers.Dense(1)
])

linear_model.compile(
    optimizer=tf.keras.optimizers.SGD(learning_rate=0.5),
    loss='mse'
)

history = linear_model.fit(X_train, y_train, epochs=200, verbose=0)

weights, bias = linear_model.layers[0].get_weights()
print("Отримані параметри моделі:")
print(f"Вага (w) = {weights[0][0]:.4f}")
print(f"Зміщення (b) = {bias[0]:.4f}")

plt.figure(figsize=(8, 4))
plt.plot(history.history['loss'], color='darkorange', linewidth=2)
plt.title("Зміна функції втрат під час навчання")
plt.xlabel("Епоха")
plt.ylabel("Середньоквадратична помилка (MSE)")
plt.grid(True)
plt.tight_layout()
plt.show()

X_test = np.linspace(0, 1, 100).reshape(-1, 1)
y_pred = linear_model.predict(X_test)

plt.figure(figsize=(8, 6))
plt.scatter(X_train, y_train, color='royalblue', alpha=0.5, label='Навчальні дані')
plt.plot(X_test, y_pred, color='crimson', linewidth=2, label='Передбачення моделі')
plt.title("Результат навчання простої нейромережі")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

sample_inputs = np.array([[0.2], [0.5], [0.8]])
predicted_outputs = linear_model.predict(sample_inputs)

print("\nПриклади прогнозів:")
for x, y_hat in zip(sample_inputs.flatten(), predicted_outputs.flatten()):
    print(f"x = {x:.2f} → передбачене y = {y_hat:.3f}")
