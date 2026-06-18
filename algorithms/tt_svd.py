# algorithms/tt_svd.py

"""
TT-SVD алгоритм: разложение плотного тензора в TT-формат.
"""
import math
from core.tt_tensor import TTTensor
from core.dense_tensor import DenseTensor
from processor_type.interface import BackendInterface
from algorithms.tensor_operations import tt_norm


def tt_svd(
        tensor: DenseTensor,
        backend: BackendInterface,
        max_rank: int | None = None,
        eps: float = 1e-10
) -> TTTensor:
    """Возвращает TTTensor — тензор в TT-формате."""
    d = tensor.ndim
    if d == 1:
        core = backend.reshape(tensor, (1, tensor.shape[0], 1))
        return TTTensor([core])

    norm_A = backend.norm(tensor)
    delta = (eps / math.sqrt(d - 1)) * norm_A if norm_A > 1e-30 else 0.0

    cores = []
    C = tensor

    for k in range(d - 1):
        r_prev = 1 if k == 0 else cores[-1].shape[2]
        n_k = tensor.shape[k]

        # Оставшиеся моды
        cols_size = 1
        for j in range(k + 1, d):
            cols_size *= tensor.shape[j]

        rows_size = r_prev * n_k

        # 1. Развертка
        mat = backend.reshape(C, (rows_size, cols_size))

        # 2. SVD
        U, S, Vt = backend.svd(mat, full_matrices=False)

        # 3. Выбор ранга
        r_k = _compute_truncated_rank(S, delta, max_rank)

        # 4. Усечение и формирование ядра
        U_trunc = _truncate_columns(U, r_k, backend)
        core_k = backend.reshape(U_trunc, (r_prev, n_k, r_k))
        cores.append(core_k)

        # 5. Остаток для следующего шага: C = diag(S) @ Vt
        S_trunc = _truncate_vector(S, r_k, backend)
        Vt_trunc = _truncate_rows(Vt, r_k, backend)
        C = _multiply_diag_matrix(S_trunc, Vt_trunc, r_k, backend)

    # Последнее ядро
    r_prev = cores[-1].shape[2]
    n_d = tensor.shape[-1]
    core_d = backend.reshape(C, (r_prev, n_d, 1))
    cores.append(core_d)

    return TTTensor(cores)


# ══════════════════════════════════════════════════
# Вспомогательные функции
# ══════════════════════════════════════════════════

def _compute_truncated_rank(
        S: DenseTensor,
        delta: float,
        max_rank: int | None
) -> int:
    """Возвращает ранг усечения по сингулярным значениям."""
    # Сначала находим числовой ранг (отсекаем машинный ноль)
    rank = 1
    max_s = S.data[0]
    for i in range(S.size):
        if S.data[i] > max(1e-12, 1e-8 * max_s):
            rank = i + 1

    # Если задан порог delta, уменьшаем ранг, пока ошибка не превысит delta
    if delta > 0:
        # Считаем сумму квадратов всех сингулярных чисел
        total_sq_sum = sum(s * s for s in S.data)
        tail_sq_sum = 0.0

        # Идем с конца, отбрасывая наименьшие
        for i in range(S.size - 1, -1, -1):
            tail_sq_sum += S.data[i] * S.data[i]
            if tail_sq_sum > delta * delta:
                # Мы отбросили слишком много, возвращаем ранг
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