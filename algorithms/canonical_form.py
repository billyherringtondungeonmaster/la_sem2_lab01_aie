# algorithms/canonical_form.py

"""
Приведение TT-тензора в канонические формы (полная правая и
левая ортогонализация ядер).
"""
from core.tt_tensor import TTTensor
from core.dense_tensor import DenseTensor
from processor_type.interface import BackendInterface


def left_canonicalize(tt: TTTensor, backend: BackendInterface) -> TTTensor:
    """Возвращает TTTensor — новый TT-тензор в лево-канонической форме."""
    cores = [c.copy() for c in tt.cores]

    for k in range(tt.order - 1):
        r_prev, n, r_next = cores[k].shape

        # 1. Разворачиваем ядро в матрицу (r_prev * n, r_next)
        mat = backend.reshape(cores[k], (r_prev * n, r_next))

        # 2. QR-разложение: mat = Q @ R
        Q, R = backend.qr(mat)

        # 3. Обновляем текущее ядро (оно становится левоортогональным)
        cores[k] = backend.reshape(Q, (r_prev, n, r_next))

        # 4. Поглощаем R в следующее ядро
        r_next_next = cores[k + 1].shape[2]
        n_next = cores[k + 1].shape[1]

        # Разворачиваем следующее ядро в (r_next, n_next * r_next_next)
        mat_next = backend.reshape(cores[k + 1], (r_next, n_next * r_next_next))
        mat_next = backend.matmul(R, mat_next)
        cores[k + 1] = backend.reshape(mat_next, (r_next, n_next, r_next_next))

    return TTTensor(cores)


def right_canonicalize(tt: TTTensor, backend: BackendInterface) -> TTTensor:
    """Возвращает TTTensor — новый TT-тензор в право-канонической форме."""
    cores = [c.copy() for c in tt.cores]

    for k in range(tt.order - 1, 0, -1):
        r_prev, n, r_next = cores[k].shape

        # 1. Разворачиваем ядро в матрицу (r_prev, n * r_next)
        mat = backend.reshape(cores[k], (r_prev, n * r_next))

        # 2. Чтобы получить правую ортогональность, делаем QR от транспонированной матрицы
        # mat^T = Q @ R  =>  mat = R^T @ Q^T
        # Здесь Q^T будет правоортогональной матрицей
        Q, R = backend.qr(backend.transpose(mat))
        Q_right = backend.transpose(Q)
        R_right = backend.transpose(R)

        # 3. Обновляем текущее ядро
        cores[k] = backend.reshape(Q_right, (r_prev, n, r_next))

        # 4. Поглощаем R_right в предыдущее ядро
        r_prev_prev = cores[k - 1].shape[0]
        n_prev = cores[k - 1].shape[1]

        mat_prev = backend.reshape(cores[k - 1], (r_prev_prev * n_prev, r_prev))
        mat_prev = backend.matmul(mat_prev, R_right)
        cores[k - 1] = backend.reshape(mat_prev, (r_prev_prev, n_prev, r_prev))

    return TTTensor(cores)


# ══════════════════════════════════════════════════
# Вспомогательные функции
# ══════════════════════════════════════════════════

def _numerical_rank(
        S: DenseTensor,
        rel_tol: float = 1e-8,
        abs_tol: float = 1e-12
) -> int:
    """Возвращает числовой ранг матрицы по вектору сингулярных значений."""
    if S.size == 0:
        return 0
    max_s = S.data[0]
    threshold = max(abs_tol, rel_tol * max_s)

    rank = 0
    for val in S.data:
        if val > threshold:
            rank += 1
        else:
            break
    return max(1, rank)  # Ранг не может быть меньше 1


def _truncate_columns(
        matrix: DenseTensor,
        rank: int,
        backend: BackendInterface
) -> DenseTensor:
    """Возвращает матрицу из первых rank столбцов."""
    m, n = matrix.shape
    data = []
    for i in range(m):
        for j in range(rank):
            data.append(matrix.data[i * n + j])
    return DenseTensor((m, rank), data=data)


def _truncate_rows(
        matrix: DenseTensor,
        rank: int,
        backend: BackendInterface
) -> DenseTensor:
    """Возвращает матрицу из первых rank строк."""
    m, n = matrix.shape
    data = []
    for i in range(rank):
        for j in range(n):
            data.append(matrix.data[i * n + j])
    return DenseTensor((rank, n), data=data)


def _truncate_vector(
        vector: DenseTensor,
        rank: int,
        backend: BackendInterface
) -> DenseTensor:
    """Возвращает вектор из первых rank элементов."""
    return DenseTensor((rank,), data=vector.data[:rank])


def _multiply_diag_matrix(
        diag_vec: DenseTensor,
        matrix: DenseTensor,
        rank: int,
        backend: BackendInterface
) -> DenseTensor:
    """Возвращает diag(diag_vec) @ matrix."""
    n = matrix.shape[1]
    data = []
    for i in range(rank):
        val = diag_vec.data[i]
        for j in range(n):
            data.append(val * matrix.data[i * n + j])
    return DenseTensor((rank, n), data=data)


def _multiply_columns_by_diag(
        matrix: DenseTensor,
        diag_vec: DenseTensor,
        backend: BackendInterface
) -> DenseTensor:
    """Возвращает matrix @ diag(diag_vec)."""
    m, n = matrix.shape
    data = []
    for i in range(m):
        for j in range(n):
            data.append(matrix.data[i * n + j] * diag_vec.data[j])
    return DenseTensor((m, n), data=data)