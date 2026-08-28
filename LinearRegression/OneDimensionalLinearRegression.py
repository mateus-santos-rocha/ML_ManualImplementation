import numpy as np
from typing import List, Tuple

# Função de Custo
def L2(y_pred_list: List, y_true_list: List) -> float:
    n_instances = len(y_pred_list)
    L2_error = sum([(y_true - y_pred) ** 2 for y_true, y_pred in zip(y_true_list, y_pred_list)]) / n_instances
    return L2_error

# Calculo da função linear
def predict(a: float, b: float, x: float) -> float:
    return a * x + b


# Derivadas Parciais
def partial_derivative_a(y_true_list: List, y_pred_list: List, x_list: List) -> float:
    n_instances = len(y_pred_list)
    return sum([(y_true - y_pred) * x for y_true, y_pred, x in zip(y_true_list, y_pred_list, x_list)]) * (-2) / n_instances

def partial_derivative_b(y_true_list: List, y_pred_list: List) -> float:
    n_instances = len(y_pred_list)
    return sum([y_true - y_pred for y_true, y_pred in zip(y_true_list, y_pred_list)]) * (-2) / n_instances

# Descida de gradiente
def gradient_descent_step_a(
    y_true_list: List,
    y_pred_list: List,
    x_list: List,
    a: float,
    learning_rate: float,
) -> float:
    new_a = a - learning_rate * partial_derivative_a(
        y_true_list=y_true_list, y_pred_list=y_pred_list, x_list=x_list
    )
    return new_a

def gradient_descent_step_b(
    y_true_list: List,
    y_pred_list: List,
    b: float,
    learning_rate: float,
) -> float:
    new_b = b - learning_rate * partial_derivative_b(
        y_true_list=y_true_list, y_pred_list=y_pred_list
    )
    return new_b

def gradient_descent_step(
    y_true_list: List,
    y_pred_list: List,
    x_list: List,
    a: float,
    b: float,
    learning_rate: float,
) -> Tuple[float, float]:
    new_a = gradient_descent_step_a(
        y_true_list=y_true_list,
        y_pred_list=y_pred_list,
        x_list=x_list,
        a=a,
        learning_rate=learning_rate,
    )
    new_b = gradient_descent_step_b(
        y_true_list=y_true_list,
        y_pred_list=y_pred_list,
        b=b,
        learning_rate=learning_rate,
    )
    return new_a, new_b

# Treinar Modelo
def train(
    x_list: List,
    y_true_list: List,
    initial_a: float,
    initial_b: float,
    learning_rate: float,
    epsilon: float = 1e-2,
    max_steps: int = 100,
) -> Tuple[float, float]:
    step = 0
    error = np.inf
    a, b = initial_a, initial_b

    y_pred_list = [predict(a=a, b=b, x=x) for x in x_list]
    error = L2(y_pred_list=y_pred_list, y_true_list=y_true_list)

    while error >= epsilon and step <= max_steps:
        a, b = gradient_descent_step(
            y_true_list=y_true_list,
            y_pred_list=y_pred_list,
            x_list=x_list,
            a=a,
            b=b,
            learning_rate=learning_rate,
        )
        y_pred_list = [predict(a=a, b=b, x=x) for x in x_list]

        error = L2(
            y_pred_list=y_pred_list,
            y_true_list=y_true_list,
        )
        step += 1

    return a, b

# Gerar casos de exemplo
def generate_linear_data(n=100, a=0, b=1, noise_std=1.0, seed=None):
    rng = np.random.default_rng(seed)

    x = rng.uniform(-10, 10, size=n)
    noise = rng.normal(0, noise_std, size=n)
    y = a + b * x + noise

    return x.tolist(), y.tolist()


# Testando
import seaborn as sns
import matplotlib.pyplot as plt

x_list, y_true_list = generate_linear_data()

initial_a, initial_b = 1, 1
learning_rate = 0.01

a, b = train(
    x_list=x_list,
    y_true_list=y_true_list,
    initial_a=initial_a,
    initial_b=initial_b,
    learning_rate=learning_rate,
)

y_pred_list = [predict(a=a, b=b, x=x) for x in x_list]

# Plottando
x_line = np.linspace(min(x_list), max(x_list), 200)
y_line = a * x_line + b

sns.scatterplot(x=x_list, y=y_true_list)
plt.plot(x_line, y_line, label=f"y = {a:.2f}x + {b:.2f}", color='red')

plt.xlabel("x")
plt.ylabel("y")
plt.title("Regressão Linear implementada na mão")
plt.legend()
plt.show()
final_error = L2(y_pred_list=y_pred_list, y_true_list=y_true_list)
print(f"Erro: {final_error:.4f}")
