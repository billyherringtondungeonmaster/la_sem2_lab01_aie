# core/utils.py

"""
Вспомогательные функции для работы с тензорами.
"""
from __future__ import annotations


def validate_shape(shape) -> tuple[int, ...]:
    """
    Проверяет, что shape — это последовательность положительных целых чисел.
    Возвращает кортеж.
    """
    if not isinstance(shape, (list, tuple)):
        raise TypeError(f"shape must be list or tuple, got {type(shape)}")
    if len(shape) == 0:
        raise ValueError("shape must not be empty")
    for dim in shape:
        if not isinstance(dim, int):
            raise TypeError(f"All dimensions must be int, got {type(dim)}")
        if dim <= 0:
            raise ValueError(f"All dimensions must be positive, got {dim}")
    return tuple(shape)


def compute_size(shape: tuple[int, ...]) -> int:
    """Произведение всех элементов shape (общее число элементов)."""
    result = 1
    for dim in shape:
        result *= dim
    return result


def compute_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    """
    Вычисляет strides для C-order (row-major).
    Пример: shape = (2, 3, 4) -> strides = (12, 4, 1)
    """
    d = len(shape)
    strides = [0] * d
    strides[-1] = 1
    for k in range(d - 2, -1, -1):
        strides[k] = strides[k + 1] * shape[k + 1]
    return tuple(strides)


def multi_index_to_flat(
    multi_index: tuple[int, ...],
    strides: tuple[int, ...],
) -> int:
    """Скалярное произведение multi_index на strides."""
    flat = 0
    for idx, stride in zip(multi_index, strides):
        flat += idx * stride
    return flat


def flat_to_multi_index(
    flat_index: int,
    shape: tuple[int, ...],
) -> tuple[int, ...]:
    """
    Обратный перевод: из плоского индекса в многомерный.
    Идём с последней моды к первой.
    """
    d = len(shape)
    multi = [0] * d
    remaining = flat_index
    for k in range(d - 1, -1, -1):
        multi[k] = remaining % shape[k]
        remaining //= shape[k]
    return tuple(multi)


def check_shapes_match(
    shape1: tuple[int, ...],
    shape2: tuple[int, ...],
) -> None:
    """Бросает ValueError, если формы не совпадают."""
    if shape1 != shape2:
        raise ValueError(f"Shape mismatch: {shape1} != {shape2}")