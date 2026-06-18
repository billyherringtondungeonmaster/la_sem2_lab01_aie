# algorithms/tt_round.py

"""
TT-округление.
"""
import math
from core.tt_tensor import TTTensor
from core.dense_tensor import DenseTensor
from processor_type.interface import BackendInterface
from algorithms.canonical_form import right_canonicalize
from algorithms.tensor_operations import tt_norm


def tt_round(
        tt: TTTensor,
        backend: BackendInterface,
        max_rank: int | None = None,
        eps: float = 1e-10
) -> TTTensor:
    """Возвращает TTTensor — новый TT-тензор с уменьшенными рангами."""
    d = tt.order
    if d == 1:
        return tt.copy()

    # 1. Правый проход (полная правая ортогонализация)
    tt_orth = right_canonicalize(tt, backend)

    # Вычисляем локальный порог
    norm_A = tt_norm(tt_orth, backend)
    delta = (eps / math.sqrt(d - 1)) * norm_A if norm_A > 1e-30 else 0.0

    cores = [c.copy() for c in tt_orth.cores]

    # 2. Левый проход (SVD-усечение)
    for k in range(d - 1):
        r_prev, n_k, r_next = cores[k].shape

        # (a) Разворачиваем в матрицу
        mat = backend.reshape(cores[k], (r_prev * n_k, r_next))

        # (b) SVD
        U, S, Vt = backend.svd(mat, full_matrices=False)

        # (c) Выбор нового ранга
        r_tilde = _compute_rank(S, delta, max_rank)

        # (d) Сворачиваем левые сингулярные векторы в новое ядро
        U_trunc = _truncate_columns(U, r_tilde, backend)
        cores[k] = backend.reshape(U_trunc, (r_prev, n_k, r_tilde))

        # (e) Поглощаем остаток в следующее ядро
        S_trunc = _truncate_vector(S, r_tilde, backend)
        Vt_trunc = _truncate_rows(Vt, r_tilde, backend)
        remainder = _multiply_diag_matrix(S_trunc, Vt_trunc, r_tilde, backend)

        # Умножаем остаток на следующее ядро
        r_next_next = cores[k + 1].shape[2]
        n_next = cores[k + 1].shape[1]

        mat_next = backend.reshape(cores[k + 1], (r_next, n_next * r_next_next))
        mat_next = backend.matmul(remainder, mat_next)
        cores[k + 1] = backend.reshape(mat_next, (r_tilde, n_next, r_next_next))

    return TTTensor(cores)


# ══════════════════════════════════════════════════
# Вспомогательные функции
# ══════════════════════════════════════════════════

def _compute_rank(
        S: DenseTensor,
        delta: float,
        max_rank: int | None
) -> int:
    """Возвращает int ранг усечения по вектору сингулярных значений."""
    rank = 1
    max_s = S.data[0]

    # Числовой ранг
    for i in range(S.size):
        if S.data[i] > max(1e-12, 1e-8 * max_s):
            rank = i + 1

    # Усечение по порогу delta
    if delta > 0:
        tail_sq_sum = 0.0
        for i in range(S.size - 1, -1, -1):
            tail_sq_sum += S.data[i] * S.data[i]
            if tail_sq_sum > delta * delta:
                rank = min(rank, i + 1)
                break
            else:
                rank = min(rank, i)

    if max_rank is not None:
        rank = min(rank, max_rank)

    return max(1, rank)


def _truncate_columns(matrix: DenseTensor, rank: int, backend: BackendInterface) -> DenseTensor:
    m, n = matrix.shape
    data = []
    for i in range(m):
        for j in range(rank):
            data.append(matrix.data[i * n + j])
    return DenseTensor((m, rank), data=data)


def _truncate_rows(matrix: DenseTensor, rank: int, backend: BackendInterface) -> DenseTensor:
    m, n = matrix.shape
    data = []
    for i in range(rank):
        for j in range(n):
            data.append(matrix.data[i * n + j])
    return DenseTensor((rank, n), data=data)


def _truncate_vector(vector: DenseTensor, rank: int, backend: BackendInterface) -> DenseTensor:
    return DenseTensor((rank,), data=vector.data[:rank])


def _multiply_diag_matrix(
        diag_vec: DenseTensor, matrix: DenseTensor, rank: int, backend: BackendInterface
) -> DenseTensor:
    n = matrix.shape[1]
    data = []
    for i in range(rank):
        val = diag_vec.data[i]
        for j in range(n):
            data.append(val * matrix.data[i * n + j])
    return DenseTensor((rank, n), data=data)