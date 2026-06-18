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
    """Возвращает новый TT-тензор в право-канонической форме."""
    cores = [c.copy() for c in tt.cores]

    for k in range(tt.order - 1, 0, -1):
        r_prev, n, r_next = cores[k].shape

        # Матрица, строки которой должны быть ортонормированы
        mat = backend.reshape(cores[k], (r_prev, n * r_next))

        # Транспонирование (сопряжение не нужно, так как данные вещественные)
        mat_h = backend.transpose(mat)  # shape (n * r_next, r_prev)
        m_h, n_h = mat_h.shape  # m_h = n * r_next, n_h = r_prev

        if m_h >= n_h:
            # Можно построить полный ортонормированный базис строк через QR
            Q_h, R_h = backend.qr(mat_h)  # Q_h: (m_h, n_h), R_h: (n_h, n_h)
            Q = backend.transpose(Q_h)  # строки Q ортонормированы, shape (r_prev, n * r_next)
            R = backend.transpose(R_h)  # R: (r_prev, r_prev)

            cores[k] = backend.reshape(Q, (r_prev, n, r_next))

            # Поглощаем R в левое ядро
            r_prev_prev, n_prev, _ = cores[k - 1].shape
            mat_prev = backend.reshape(cores[k - 1], (r_prev_prev * n_prev, r_prev))
            mat_prev = backend.matmul(mat_prev, R)
            cores[k - 1] = backend.reshape(mat_prev, (r_prev_prev, n_prev, r_prev))
        else:
            # n*r_next < r_prev – матрица mat "высокая", mat_h "широкая".
            # Необходимо понизить ранг связи через SVD.
            U, S, Vh = backend.svd(mat, full_matrices=False)
            # U: (r_prev, K), S: (K,), Vh: (K, n*r_next), где K = n*r_next

            new_r_prev = Vh.shape[0]  # K
            cores[k] = backend.reshape(Vh, (new_r_prev, n, r_next))

            # Поглощаем U @ diag(S) в левое ядро
            R_factor = _multiply_columns_by_diag(U, S, backend)  # shape (r_prev, new_r_prev)

            r_prev_prev, n_prev, _ = cores[k - 1].shape
            mat_prev = backend.reshape(cores[k - 1], (r_prev_prev * n_prev, r_prev))
            mat_prev = backend.matmul(mat_prev, R_factor)
            # ВАЖНО: ранг по последнему измерению теперь new_r_prev!
            cores[k - 1] = backend.reshape(mat_prev, (r_prev_prev, n_prev, new_r_prev))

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