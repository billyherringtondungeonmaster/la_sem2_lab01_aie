# core/tt_tensor.py

"""
Тензор в TT-формате (Tensor Train).
"""

from __future__ import annotations

import random as _random

from core.dense_tensor import DenseTensor
from core.utils import validate_shape, compute_size
from core import linalg


def _get_core_slice(core: DenseTensor, idx: int) -> DenseTensor:
    """
    Вспомогательная функция.
    Извлекает из 3D ядра (r_left, n_k, r_right) матрицу (r_left, r_right)
    по фиксированному индексу idx второй моды (n_k).
    """
    r_left, n_k, r_right = core.shape
    data = []
    # В C-order элементы core[a, idx, b] лежат в плоском массиве по адресу:
    # a * (n_k * r_right) + idx * r_right + b
    stride_a = n_k * r_right
    offset_idx = idx * r_right

    for a in range(r_left):
        base = a * stride_a + offset_idx
        for b in range(r_right):
            data.append(core.data[base + b])

    return DenseTensor((r_left, r_right), data=data)


class TTTensor:
    """
    Тензор в TT-формате.
    """

    __slots__ = ('cores', 'order', 'shape', 'ranks')

    # ────────────────────────────────────────────
    # Конструкторы
    # ────────────────────────────────────────────

    def __init__(self, cores: list[DenseTensor]) -> None:
        """Создаёт TT-тензор из списка ядер."""
        if not cores:
            raise ValueError("cores list cannot be empty")

        self.cores = cores
        self.order = len(cores)

        ranks = []
        shape = []

        for k, core in enumerate(cores):
            if core.ndim != 3:
                raise ValueError(f"Core {k} must be 3D, got {core.ndim}D")

            r_left, n_k, r_right = core.shape
            shape.append(n_k)

            if k == 0:
                # Разрешаем любой r_left для гибкости, но запоминаем его
                ranks.append(r_left)

            if k > 0:
                if r_left != ranks[-1]:
                    raise ValueError(f"Rank mismatch between core {k - 1} and core {k}")

            ranks.append(r_right)

        # Проверку на ranks[-1] == 1 тоже можно ослабить для промежуточных вычислений,
        # но для финального результата она важна. Оставим пока как есть.
        # if ranks[-1] != 1:
        #     raise ValueError(f"Last core must have right rank 1, got {ranks[-1]}")

        self.shape = tuple(shape)
        self.ranks = tuple(ranks)

    @staticmethod
    def random(shape, ranks, seed=None):
        """Создаёт случайный TT-тензор с заданными рангами."""
        if seed is not None:
            _random.seed(seed)

        shape = validate_shape(shape)
        d = len(shape)

        # Нормализуем ranks
        if isinstance(ranks, int):
            ranks = [1] + [ranks] * (d - 1) + [1]
        else:
            ranks = list(ranks)
            if len(ranks) == d - 1:
                ranks = [1] + ranks + [1]
            elif len(ranks) == d + 1:
                if ranks[0] != 1 or ranks[-1] != 1:
                    raise ValueError("Boundary ranks must be 1")
            else:
                raise ValueError("Invalid ranks length")

        cores = []
        for k in range(d):
            r_left = ranks[k]
            n_k = shape[k]
            r_right = ranks[k + 1]

            size = r_left * n_k * r_right
            data = [_random.uniform(-1.0, 1.0) for _ in range(size)]
            core = DenseTensor((r_left, n_k, r_right), data=data)
            cores.append(core)

        return TTTensor(cores)

    # ────────────────────────────────────────────
    # Доступ к элементам
    # ────────────────────────────────────────────

    def get_element(self, indices: tuple[int, ...] | list[int]) -> float:
        """Возвращает элемент TT-тензора по его мультииндексу."""
        if len(indices) != self.order:
            raise ValueError(f"Expected {self.order} indices, got {len(indices)}")

        # Начинаем с первого ядра: G_0[i_0] имеет форму (1, r_1)
        res = _get_core_slice(self.cores[0], indices[0])

        # Последовательно перемножаем матрицы-слайсы
        for k in range(1, self.order):
            slice_k = _get_core_slice(self.cores[k], indices[k])
            res = linalg.matmul(res, slice_k)

        # В итоге res имеет форму (1, 1)
        return res.data[0]

    # ────────────────────────────────────────────
    # Восстановление полного тензора
    # ────────────────────────────────────────────

    def full(self) -> DenseTensor:
        """Возвращает полный DenseTensor из его TT-формата."""
        # Начинаем с первого ядра. G0 имеет форму (1, n0, r1).
        # Свернем его в (n0, r1)
        r0, n0, r1 = self.cores[0].shape
        # Данные первого ядра уже лежат в порядке C-order.
        # reshape(1, n0, r1) -> (n0, r1)
        current = self.cores[0].reshape((n0, r1))

        for k in range(1, self.order):
            core = self.cores[k]
            r_prev, nk, r_next = core.shape

            # Нам нужно умножить current (N, r_prev) на core.
            # Core нужно представить как матрицу (r_prev, nk * r_next).
            # Тогда результат будет (N, nk * r_next) = (N * nk, r_next).

            core_mat = core.reshape((r_prev, nk * r_next))

            # Умножаем: current @ core_mat
            current = linalg.matmul(current, core_mat)

        # В конце current имеет форму (TotalSize, 1).
        # Сворачиваем в исходный shape.
        return current.reshape(self.shape)

    # ────────────────────────────────────────────
    # Информация и отладка
    # ────────────────────────────────────────────

    def core_sizes(self) -> list[tuple[int, ...]]:
        """Возвращает размеры всех ядер."""
        return [core.shape for core in self.cores]

    def total_storage(self) -> int:
        """Возвращает общее число элементов во всех ядрах."""
        return sum(core.size for core in self.cores)

    def compression_ratio(self) -> float:
        """Возвращает отношение числа элементов полного тензора к числу элементов TT-тензора."""
        full_size = compute_size(self.shape)
        tt_size = self.total_storage()
        if tt_size == 0:
            return 0.0
        return full_size / tt_size

    def copy(self) -> TTTensor:
        """Возвращает глубокую копию TT-тензора."""
        return TTTensor([core.copy() for core in self.cores])

    def __repr__(self) -> str:
        """Возвращает строковое представление TT-тензора для отладки."""
        lines = [
            f"TTTensor(order={self.order}, shape={self.shape}, ranks={self.ranks})",
            f"  cores: {self.core_sizes()}",
            f"  total storage: {self.total_storage()}"
        ]
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.__repr__()