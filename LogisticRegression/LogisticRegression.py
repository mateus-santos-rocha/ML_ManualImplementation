from collections.abc import Iterable
import numpy as np
from typing import Tuple


def sigmoid(x: float) -> float:
    return 1 / (1 + np.exp(-x))


def predict_proba(weights: np.ndarray, bias: float, X: np.ndarray) -> float:
    y_pred_linear = np.dot(weights, X) + bias
    return sigmoid(y_pred_linear)


def predict(weights: np.ndarray, bias: float, X: np.ndarray, threshold: float = 0.5) -> int:
    y_pred_proba = predict_proba(weights=weights, bias=bias, X=X)
    return 1 if y_pred_proba >= threshold else 0


def cross_entropy_loss(y_true_list: Iterable, y_pred_proba_list: Iterable, eps: float = 1e-15) -> float:
    y_true = np.asarray(y_true_list, dtype=float)
    y_pred = np.clip(np.asarray(y_pred_proba_list, dtype=float), eps, 1 - eps)
    return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))


def gradient_descent_step_weights(
        X_list: np.ndarray,
        y_true_list: Iterable,
        y_pred_proba_list: Iterable,
        learning_rate: float,
        weights: np.ndarray
        ) -> np.ndarray:
    errors = np.asarray(y_pred_proba_list) - np.asarray(y_true_list)
    gradient = np.dot(errors, X_list) / len(y_true_list)
    return weights - learning_rate * gradient


def gradient_descent_step_bias(
        y_true_list: Iterable,
        y_pred_proba_list: Iterable,
        learning_rate: float,
        bias: float
        ) -> float:
    errors = np.asarray(y_pred_proba_list) - np.asarray(y_true_list)
    return bias - learning_rate * np.mean(errors)


def gradient_descent_step(
        X_list: np.ndarray,
        y_true_list: Iterable,
        y_pred_proba_list: Iterable,
        learning_rate: float,
        weights: np.ndarray,
        bias: float
        ) -> Tuple[np.ndarray, float]:
    weights = gradient_descent_step_weights(
        X_list=X_list,
        y_true_list=y_true_list,
        y_pred_proba_list=y_pred_proba_list,
        learning_rate=learning_rate,
        weights=weights
    )
    bias = gradient_descent_step_bias(
        y_true_list=y_true_list,
        y_pred_proba_list=y_pred_proba_list,
        learning_rate=learning_rate,
        bias=bias
    )
    return weights, bias


def fit(
        X_list: Iterable,
        y_list: Iterable,
        threshold: float = 0.5,
        max_steps: int = 1000,
        early_stop_threshold: float = 1e-6,
        learning_rate: float = 0.1
        ) -> Tuple[np.ndarray, float]:
    X_array = np.asarray(X_list, dtype=float)
    y_array = np.asarray(y_list, dtype=float)
    dimension = X_array.shape[1]

    weights = np.zeros(dimension)
    bias = 0.0

    y_pred_proba_list = [predict_proba(weights=weights, bias=bias, X=X) for X in X_array]
    error = cross_entropy_loss(y_true_list=y_array, y_pred_proba_list=y_pred_proba_list)

    step = 0
    while error >= early_stop_threshold and step < max_steps:
        weights, bias = gradient_descent_step(
            X_list=X_array,
            y_true_list=y_array,
            y_pred_proba_list=y_pred_proba_list,
            learning_rate=learning_rate,
            weights=weights,
            bias=bias
        )

        y_pred_proba_list = [predict_proba(weights=weights, bias=bias, X=X) for X in X_array]
        error = cross_entropy_loss(y_true_list=y_array, y_pred_proba_list=y_pred_proba_list)

        step += 1

    return weights, bias