# algorithms/tensor_operations.py

"""
Базовые операции с TT-тензорами.
"""
import math
from core.tt_tensor import TTTensor
from core.dense_tensor import DenseTensor
from processor_type.interface import BackendInterface

Number = int | float


def tt_add(
        tt1: TTTensor,
        tt2: TTTensor,
        backend: BackendInterface
) -> TTTensor:
    """Возвращает результат поэлементного сложения двух TT-тензоров."""
    if tt1.shape != tt2.shape:
        raise ValueError("Shapes must match for tt_add")

    cores = []
    d = tt1.order

    for k in range(d):
        r1_prev, n, r1_next = tt1.cores[k].shape
        r2_prev, _, r2_next = tt2.cores[k].shape

        if k == 0:
            # Первое ядро: горизонтальная склейка [A | B]
            # Форма: (1, n, r1_next + r2_next)
            new_r_prev = 1
            new_r_next = r1_next + r2_next
            data = [0.0] * (new_r_prev * n * new_r_next)
            for i in range(n):
                # Блок A
                for c in range(r1_next):
                    val = tt1.cores[k].data[0 * (n * r1_next) + i * r1_next + c]
                    data[0 * (n * new_r_next) + i * new_r_next + c] = val
                # Блок B
                for c in range(r2_next):
                    val = tt2.cores[k].data[0 * (n * r2_next) + i * r2_next + c]
                    data[0 * (n * new_r_next) + i * new_r_next + (r1_next + c)] = val

        elif k == d - 1:
            # Последнее ядро: вертикальная склейка [A; B]
            # Форма: (r1_prev + r2_prev, n, 1)
            new_r_prev = r1_prev + r2_prev
            new_r_next = 1
            data = [0.0] * (new_r_prev * n * new_r_next)
            for i in range(n):
                # Блок A
                for r in range(r1_prev):
                    val = tt1.cores[k].data[r * (n * r1_next) + i * r1_next + 0]
                    data[r * (n * new_r_next) + i * new_r_next + 0] = val
                # Блок B
                for r in range(r2_prev):
                    val = tt2.cores[k].data[r * (n * r2_next) + i * r2_next + 0]
                    data[(r1_prev + r) * (n * new_r_next) + i * new_r_next + 0] = val

        else:
            # Средние ядра: блочная диагональ [[A, 0], [0, B]]
            # Форма: (r1_prev + r2_prev, n, r1_next + r2_next)
            new_r_prev = r1_prev + r2_prev
            new_r_next = r1_next + r2_next
            data = [0.0] * (new_r_prev * n * new_r_next)
            for i in range(n):
                # Блок A (верхний левый)
                for r in range(r1_prev):
                    for c in range(r1_next):
                        val = tt1.cores[k].data[r * (n * r1_next) + i * r1_next + c]
                        data[r * (n * new_r_next) + i * new_r_next + c] = val
                # Блок B (нижний правый)
                for r in range(r2_prev):
                    for c in range(r2_next):
                        val = tt2.cores[k].data[r * (n * r2_next) + i * r2_next + c]
                        row_idx = r1_prev + r
                        col_idx = r1_next + c
                        data[row_idx * (n * new_r_next) + i * new_r_next + col_idx] = val

        cores.append(DenseTensor((new_r_prev, n, new_r_next), data=data))

    return TTTensor(cores)


def tt_scalar_mul(tt: TTTensor, alpha: Number, backend: BackendInterface) -> TTTensor:
    """Возвращает результат умножения TT-тензора на скаляр."""
    cores = [c.copy() for c in tt.cores]
    # Домножаем первое ядро на скаляр
    cores[0] = backend.scale(cores[0], alpha)
    return TTTensor(cores)


def tt_hadamard(tt1: TTTensor, tt2: TTTensor, backend: BackendInterface) -> TTTensor:
    """Возвращает результат поэлементного произведения (Адамара)."""
    if tt1.shape != tt2.shape:
        raise ValueError("Shapes must match for tt_hadamard")

    cores = []
    for k in range(tt1.order):
        r1_prev, n, r1_next = tt1.cores[k].shape
        r2_prev, _, r2_next = tt2.cores[k].shape

        new_r_prev = r1_prev * r2_prev
        new_r_next = r1_next * r2_next
        data = [0.0] * (new_r_prev * n * new_r_next)

        # Кронекерово произведение для каждого i
        for i in range(n):
            for r1_r in range(r1_prev):
                for r1_c in range(r1_next):
                    val1 = tt1.cores[k].data[r1_r * (n * r1_next) + i * r1_next + r1_c]

                    for r2_r in range(r2_prev):
                        for r2_c in range(r2_next):
                            val2 = tt2.cores[k].data[r2_r * (n * r2_next) + i * r2_next + r2_c]

                            new_r = r1_r * r2_prev + r2_r
                            new_c = r1_c * r2_next + r2_c

                            data[new_r * (n * new_r_next) + i * new_r_next + new_c] = val1 * val2

        cores.append(DenseTensor((new_r_prev, n, new_r_next), data=data))

    return TTTensor(cores)


def tt_dot(tt1: TTTensor, tt2: TTTensor, backend: BackendInterface) -> Number:
    """Возвращает скалярное произведение двух TT-тензоров: <tt1, tt2>."""
    if tt1.shape != tt2.shape:
        raise ValueError("Shapes must match for tt_dot")

    # Z_1 = sum_{i_1} (G_1^A[i_1])^T @ G_1^B[i_1]
    n_0 = tt1.shape[0]
    r1_A = tt1.cores[0].shape[2]
    r1_B = tt2.cores[0].shape[2]

    Z_data = [0.0] * (r1_A * r1_B)

    for i in range(n_0):
        # G_1^A[i] shape: (1, r1_A) -> просто вектор-строка
        # G_1^B[i] shape: (1, r1_B) -> просто вектор-строка
        for a in range(r1_A):
            val_a = tt1.cores[0].data[0 * (n_0 * r1_A) + i * r1_A + a]
            for b in range(r1_B):
                val_b = tt2.cores[0].data[0 * (n_0 * r1_B) + i * r1_B + b]
                Z_data[a * r1_B + b] += val_a * val_b

    # Последовательные проходы
    for k in range(1, tt1.order):
        n_k = tt1.shape[k]
        r_prev_A = tt1.cores[k].shape[0]
        r_prev_B = tt2.cores[k].shape[0]
        r_next_A = tt1.cores[k].shape[2]
        r_next_B = tt2.cores[k].shape[2]

        new_Z_data = [0.0] * (r_next_A * r_next_B)

        for i in range(n_k):
            for a_prev in range(r_prev_A):
                for a_next in range(r_next_A):
                    val_a = tt1.cores[k].data[a_prev * (n_k * r_next_A) + i * r_next_A + a_next]
                    if val_a == 0.0: continue

                    for b_prev in range(r_prev_B):
                        z_val = Z_data[a_prev * r_prev_B + b_prev]
                        if z_val == 0.0: continue

                        for b_next in range(r_next_B):
                            val_b = tt2.cores[k].data[b_prev * (n_k * r_next_B) + i * r_next_B + b_next]
                            new_Z_data[a_next * r_next_B + b_next] += val_a * z_val * val_b

        Z_data = new_Z_data

    return Z_data[0]


def tt_norm(tt: TTTensor, backend: BackendInterface) -> float:
    """Возвращает Фробениусову норму TT-тензора."""
    return math.sqrt(max(0.0, tt_dot(tt, tt, backend)))


def tt_diff_norm(tt1: TTTensor, tt2: TTTensor, backend: BackendInterface) -> float:
    """Возвращает норму разности: ||tt1 - tt2||_F."""
    # ||A - B||^2 = ||A||^2 - 2<A, B> + ||B||^2
    norm_sq = tt_norm(tt1) ** 2 - 2 * tt_dot(tt1, tt2, backend) + tt_norm(tt2) ** 2
    return math.sqrt(max(0.0, norm_sq))