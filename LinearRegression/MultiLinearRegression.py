import numpy as np
from typing import List, Tuple
from numpy import array as Array

# Função de Custo
def L2(y_pred_list: List, y_true_list: List) -> float:
    n_instances = len(y_pred_list)
    L2_error = sum([(y_true - y_pred) ** 2 for y_true, y_pred in zip(y_true_list, y_pred_list)]) / n_instances
    return L2_error

# Calculo da função linear
def predict(A: Array, b: float, X: Array) -> float:
    return (A.T @ X + b)[0][0]

# Derivadas Parciais
def partial_derivative_a(y_true_list: List, y_pred_list: List, x_list: List) -> Array:
    n_instances = len(y_pred_list)
    return sum([
        (y_true - y_pred) * x
        for y_true, y_pred, x in zip(y_true_list, y_pred_list, x_list)
    ]) * (-2) / n_instances

def partial_derivative_b(y_true_list, y_pred_list):
    n = len(y_true_list)
    return (-2 / n) * sum(y_true - y_pred
                          for y_true, y_pred in zip(y_true_list, y_pred_list))

# Descida de gradiente
def gradient_descent_step_A(
    y_true_list: List,
    y_pred_list: List,
    x_list: List,
    A: float,
    learning_rate: float,
) -> float:
    new_A = A - learning_rate * partial_derivative_a(
        y_true_list=y_true_list, y_pred_list=y_pred_list, x_list=x_list
    )
    return new_A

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
    A: Array,
    b: float,
    learning_rate: float,
) -> Tuple:
    new_A = gradient_descent_step_A(
        y_true_list=y_true_list,
        y_pred_list=y_pred_list,
        x_list=x_list,
        A=A,
        learning_rate=learning_rate,
    )
    new_b = gradient_descent_step_b(
        y_true_list=y_true_list,
        y_pred_list=y_pred_list,
        b=b,
        learning_rate=learning_rate,
    )
    return new_A, new_b

# Treinar Modelo
def train(
    x_list: List,
    y_true_list: List,
    initial_A: Array,
    initial_b: float,
    learning_rate: float,
    epsilon: float = 1e-2,
    max_steps: int = 100,
) -> Tuple[float]:
    step = 0
    error = np.inf
    A, b = initial_A, initial_b

    y_pred_list = [predict(A=A, b=b, X=X) for X in x_list]
    error = L2(y_pred_list=y_pred_list, y_true_list=y_true_list)

    while error >= epsilon and step <= max_steps:
        A, b = gradient_descent_step(
            y_true_list=y_true_list,
            y_pred_list=y_pred_list,
            x_list=x_list,
            A=A,
            b=b,
            learning_rate=learning_rate,
        )
        y_pred_list = [predict(A=A, b=b, X=X) for X in x_list]

        error = L2(
            y_pred_list=y_pred_list,
            y_true_list=y_true_list,
        )
        step += 1

    return A, b

# Gerar casos de exemplo
def generate_linear_data(n=100, A=None, b=1.0, noise_std=1.0, seed=None):
    rng = np.random.default_rng(seed)

    # Exemplo padrão com 2 variáveis
    if A is None:
        A = np.array([[2.0],
                      [-1.0]])

    m = A.shape[0]

    # Matriz de features: n amostras, m variáveis
    X = rng.uniform(-10, 10, size=(n, m))

    # Ruído
    noise = rng.normal(0, noise_std, size=n)

    # y = X @ A + b + ruído
    y = (X @ A).flatten() + b + noise

    # Converter cada linha em vetor coluna (m,1)
    x_list = [x.reshape(m, 1) for x in X]

    return x_list, y.tolist()


# Testando
A_real = np.array([[3.0],
                   [2.0],
                   [-1.0]])

b_real = 5

x_list, y_true_list = generate_linear_data(
    n=200,
    A=A_real,
    b=b_real,
    noise_std=0.5,
    seed=42,
)

# Inicialização do modelo
initial_A = np.zeros((3, 1))
initial_b = 4

A, b = train(
    x_list=x_list,
    y_true_list=y_true_list,
    initial_A=initial_A,
    initial_b=initial_b,
    learning_rate=0.001,
    max_steps=500,
)

# Gerar previsões
y_pred_list = [predict(A=A, b=b, X=x) for x in x_list]

# Calcular erro L2 (MSE)
erro = L2(y_pred_list=y_pred_list, y_true_list=y_true_list)

print("Erro L2:", erro)

print("Coeficientes reais:")
print(A_real.flatten())

print("Coeficientes aprendidos:")
print(A.flatten())

print(f"Bias real: {b_real:.4f}")
print(f"Bias aprendido: {b:.4f}")
