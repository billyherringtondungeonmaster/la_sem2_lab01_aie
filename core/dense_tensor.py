# core/dense_tensor.py

"""Функции для работы с тензорами в стандартной плотной форме."""

from __future__ import annotations

import random
import math

from core.utils import (
    validate_shape,
    compute_size,
    compute_strides,
    multi_index_to_flat,
    flat_to_multi_index,
    check_shapes_match,
)


class DenseTensor:
    """
    Плотный тензор произвольного порядка.

    Атрибуты:
        shape:   кортеж размеров по каждой моде (n_0, n_1, ..., n_{d-1})
        ndim:    порядок тензора (число мод)
        size:    общее число элементов
        data:    плоский список значений (row-major / C-order)
        strides: шаги для перевода мультииндекса в плоский индекс
    """

    __slots__ = ('shape', 'ndim', 'size', 'data', 'strides')

    # ────────────────────────────────────────────
    # Конструкторы
    # ────────────────────────────────────────────

    def __init__(
            self,
            shape: tuple[int, ...] | list[int],
            data: list[float] | None = None,
            fill: float = 0.0
    ) -> None:
        """
        Создаёт тензор заданной формы.
        """
        self.shape = validate_shape(shape)
        self.ndim = len(self.shape)
        self.size = compute_size(self.shape)
        self.strides = compute_strides(self.shape)

        if data is not None:
            if len(data) != self.size:
                raise ValueError(f"data length {len(data)} != expected size {self.size}")
            self.data = [float(x) for x in data]
        else:
            self.data = [float(fill)] * self.size

    @staticmethod
    def zeros(shape: tuple[int, ...] | list[int]) -> DenseTensor:
        """Возвращает тензор, заполненный нулями."""
        return DenseTensor(shape, fill=0.0)

    @staticmethod
    def ones(shape: tuple[int, ...] | list[int]) -> DenseTensor:
        """Возвращает тензор, заполненный единицами."""
        return DenseTensor(shape, fill=1.0)

    @staticmethod
    def random(
            shape: tuple[int, ...] | list[int],
            low: int = -5,
            high: int = 5,
            integer: bool = True,
            seed: int | None = None
    ) -> DenseTensor:
        """Возвращает тензор со случайными значениями."""
        if seed is not None:
            random.seed(seed)
        shape = validate_shape(shape)
        size = compute_size(shape)
        if integer:
            data = [float(random.randint(low, high)) for _ in range(size)]
        else:
            data = [random.uniform(low, high) for _ in range(size)]
        return DenseTensor(shape, data=data)

    @staticmethod
    def from_nested_list(nested: list) -> DenseTensor:
        """Создаёт тензор из вложенного списка Python."""

        def get_shape(lst):
            shape = []
            curr = lst
            while isinstance(curr, (list, tuple)):
                shape.append(len(curr))
                curr = curr[0] if curr else []
            return tuple(shape)

        def flatten(lst):
            res = []
            for item in lst:
                if isinstance(item, (list, tuple)):
                    res.extend(flatten(item))
                else:
                    res.append(float(item))
            return res

        shape = get_shape(nested)
        data = flatten(nested)
        return DenseTensor(shape, data=data)

    # ────────────────────────────────────────────
    # Индексация
    # ────────────────────────────────────────────

    def _validate_index(
            self,
            multi_index: tuple[int, ...] | int
    ) -> tuple[int, ...]:
        """Возвращает нормализованный мультииндекс в виде кортежа."""
        if isinstance(multi_index, int):
            if multi_index < 0 or multi_index >= self.size:
                raise IndexError(f"Flat index {multi_index} out of range [0, {self.size})")
            return (multi_index,)

        if not isinstance(multi_index, tuple):
            raise TypeError(f"Index must be tuple or int, got {type(multi_index)}")
        if len(multi_index) != self.ndim:
            raise IndexError(f"Expected {self.ndim} indices, got {len(multi_index)}")
        for i, idx in enumerate(multi_index):
            if idx < 0 or idx >= self.shape[i]:
                raise IndexError(f"Index {idx} out of range for mode {i} with size {self.shape[i]}")
        return multi_index

    def __getitem__(self, multi_index: tuple[int, ...] | int) -> float:
        """Возвращает значение элемента по заданному мультииндексу."""
        if isinstance(multi_index, int):
            if multi_index < 0 or multi_index >= self.size:
                raise IndexError(f"Flat index {multi_index} out of range")
            return self.data[multi_index]

        idx = self._validate_index(multi_index)
        flat = multi_index_to_flat(idx, self.strides)
        return self.data[flat]

    def __setitem__(
            self,
            multi_index: tuple[int, ...] | int,
            value: float
    ) -> None:
        """Устанавливает новое значение элемента по заданному мультииндексу."""
        if isinstance(multi_index, int):
            if multi_index < 0 or multi_index >= self.size:
                raise IndexError(f"Flat index {multi_index} out of range")
            self.data[multi_index] = float(value)
            return

        idx = self._validate_index(multi_index)
        flat = multi_index_to_flat(idx, self.strides)
        self.data[flat] = float(value)

    # ────────────────────────────────────────────
    # Преобразования формы
    # ────────────────────────────────────────────

    def reshape(self, new_shape: tuple[int, ...] | list[int]) -> DenseTensor:
        """Возвращает новый объект тензора с новой формой и скопированными данными."""
        new_shape = validate_shape(new_shape)
        new_size = compute_size(new_shape)
        if new_size != self.size:
            raise ValueError(f"Cannot reshape tensor of size {self.size} to shape {new_shape} (size {new_size})")
        return DenseTensor(new_shape, data=list(self.data))

    def unfolding(self, mode: int) -> DenseTensor:
        """Возвращает матрицу — развертку тензора по моде mode."""
        if mode < 0 or mode >= self.ndim:
            raise ValueError(f"mode must be in [0, {self.ndim}), got {mode}")

        rows = self.shape[mode]
        cols = self.size // rows
        result_data = [0.0] * (rows * cols)

        for flat_idx in range(self.size):
            multi = flat_to_multi_index(flat_idx, self.shape)
            row = multi[mode]

            # Формируем мультииндекс и shape для столбца (все моды кроме mode)
            col_multi = multi[:mode] + multi[mode + 1:]
            col_shape = self.shape[:mode] + self.shape[mode + 1:]
            if col_shape:
                col_strides = compute_strides(col_shape)
                col = multi_index_to_flat(col_multi, col_strides)
            else:
                col = 0

            result_data[row * cols + col] = self.data[flat_idx]

        return DenseTensor((rows, cols), data=result_data)

    def left_unfolding(self, k: int) -> DenseTensor:
        """Возвращает матрицу — "левую развертку" тензора для TT-SVD."""
        if k < 0 or k >= self.ndim - 1:
            raise ValueError(f"k must be in [0, {self.ndim - 2}], got {k}")

        left_shape = self.shape[:k + 1]
        right_shape = self.shape[k + 1:]
        rows = compute_size(left_shape)
        cols = compute_size(right_shape)
        result_data = [0.0] * (rows * cols)

        left_strides = compute_strides(left_shape) if left_shape else ()
        right_strides = compute_strides(right_shape) if right_shape else ()

        for flat_idx in range(self.size):
            multi = flat_to_multi_index(flat_idx, self.shape)
            left_multi = multi[:k + 1]
            right_multi = multi[k + 1:]

            row = multi_index_to_flat(left_multi, left_strides) if left_strides else 0
            col = multi_index_to_flat(right_multi, right_strides) if right_strides else 0

            result_data[row * cols + col] = self.data[flat_idx]

        return DenseTensor((rows, cols), data=result_data)

    # ────────────────────────────────────────────
    # Копирование
    # ────────────────────────────────────────────

    def copy(self) -> DenseTensor:
        """Возвращает глубокую копию тензора."""
        return DenseTensor(self.shape, data=list(self.data))

    # ────────────────────────────────────────────
    # Арифметика
    # ────────────────────────────────────────────

    def norm(self) -> float:
        """Возвращает Фробениусову норму тензора."""
        return math.sqrt(sum(x * x for x in self.data))

    def __add__(self, other: DenseTensor) -> DenseTensor:
        """Возвращает тензор — результат поэлементного сложения: t1 + t2."""
        check_shapes_match(self.shape, other.shape)
        return DenseTensor(self.shape, data=[a + b for a, b in zip(self.data, other.data)])

    def __sub__(self, other: DenseTensor) -> DenseTensor:
        """Возвращает тензор — результат поэлементного вычитания: t1 - t2."""
        check_shapes_match(self.shape, other.shape)
        return DenseTensor(self.shape, data=[a - b for a, b in zip(self.data, other.data)])

    def __mul__(self, scalar: float | int) -> DenseTensor:
        """Возвращает тензор — результат умножения тензора на скаляр: t1 * scalar."""
        return DenseTensor(self.shape, data=[x * scalar for x in self.data])

    def __rmul__(self, scalar: float | int) -> DenseTensor:
        """Возвращает тензор — результат умножения тензора на скаляр: scalar * t1."""
        return self.__mul__(scalar)

    def __neg__(self) -> DenseTensor:
        """Возвращает тензор — результат умножения тензора на -1."""
        return self * (-1)

    # ────────────────────────────────────────────
    # Сравнение и отладка
    # ────────────────────────────────────────────

    def allclose(
            self,
            other: DenseTensor,
            atol: float = 1e-8,
            rtol: float = 1e-5
    ) -> bool:
        """
        Возвращает True, если тензоры равны с заданной точностью.
        Условие: |a - b| <= atol + rtol * max(|a|, |b|)
        """
        if self.shape != other.shape:
            return False
        for a, b in zip(self.data, other.data):
            if abs(a - b) > atol + rtol * max(abs(a), abs(b)):
                return False
        return True

    def to_nested_list(self) -> list:
        """Возвращает тензор в формате вложенного списка."""

        def build(dim, offset):
            if dim == self.ndim - 1:
                return self.data[offset: offset + self.shape[dim]]
            res = []
            step = compute_size(self.shape[dim + 1:])
            for i in range(self.shape[dim]):
                res.append(build(dim + 1, offset + i * step))
            return res

        if self.ndim == 0:
            return self.data[0] if self.data else []
        return build(0, 0)

    def __repr__(self) -> str:
        """Возвращает строковое представление тензора для отладки."""
        return f"DenseTensor(shape={self.shape}, data={self.data})"

    def __str__(self) -> str:
        """Возвращает строковое представление тензора для отладки."""
        return self.__repr__()