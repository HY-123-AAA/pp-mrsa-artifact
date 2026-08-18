import random
import numpy as np
import warnings
from sklearn.cluster import KMeans
from sklearn.metrics import jaccard_score

try:
    from gap_statistic import OptimalK
    _HAS_GAP_STATISTIC = True
except Exception:
    OptimalK = None
    _HAS_GAP_STATISTIC = False

warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)

from sklearn.metrics.pairwise import cosine_similarity
from utils.util import jaccard_kmeans_clustering


def sigGen(matrix, randomSeq, active_rows_per_col=None):
    """
    * generate the signature vector
    :param matrix: a ndarray var
    :return a signature vector: a list var

    向量化版本：
    对每一列，只在该列非零的行里找“在当前随机排列中最先出现”的那个行号。
    这样避免 Python 层逐行扫描整个 randomSeq。
    """
    matrix = np.asarray(matrix)
    randomSeq = np.asarray(randomSeq)

    n_cols = int(matrix.shape[1])
    result = [-1 for _ in range(n_cols)]

    if active_rows_per_col is None:
        active_rows_per_col = [np.flatnonzero(matrix[:, col]) for col in range(n_cols)]

    # inv_perm[x] = 行 x 在 randomSeq 中出现的位置
    inv_perm = np.empty_like(randomSeq)
    inv_perm[randomSeq] = np.arange(randomSeq.shape[0], dtype=inv_perm.dtype)

    for col in range(n_cols):
        active_rows = active_rows_per_col[col]
        if active_rows.size == 0:
            continue

        best_local_idx = int(np.argmin(inv_perm[active_rows]))
        result[col] = int(active_rows[best_local_idx])

    return result


def sigMatrixGen(input_matrix, random_R, n):
    """
    generate the sig matrix
    :param input_matrix: naarray var
    :param n: the row number of sig matrix which we set
    :return sig matrix: ndarray var

    向量化版本：
    先把每一列非零行预计算出来，再对每个随机排列只做一次逆排列映射，
    避免原来 Python 双重循环在大维度参数上卡很久。
    """
    input_matrix = np.asarray(input_matrix)

    if input_matrix.ndim != 2:
        raise ValueError(f"input_matrix must be 2-D, got shape={input_matrix.shape}")

    n = int(n)
    if n <= 0:
        return np.empty((0, input_matrix.shape[1]), dtype=np.int64)

    active_rows_per_col = [
        np.flatnonzero(input_matrix[:, col]) for col in range(input_matrix.shape[1])
    ]

    result = np.empty((n, input_matrix.shape[1]), dtype=np.int64)

    for i in range(n):
        result[i, :] = np.asarray(
            sigGen(input_matrix, random_R[i], active_rows_per_col=active_rows_per_col),
            dtype=np.int64
        )

    return result


def quan_params(input_matrix, threshold):
    for idx, row in enumerate(input_matrix):
        for i in range(len(row)):
            if abs(row[i]) < threshold:
                input_matrix[idx][i] = 0
            else:
                input_matrix[idx][i] = 1

    return input_matrix


def real_sim(input_matrix):
    row_num = input_matrix.shape[0]
    total = 0
    sim = 0
    for row in range(row_num):
        if input_matrix[row][0] == 1 or input_matrix[row][1] == 1:
            total += 1
            if input_matrix[row][0] == input_matrix[row][1]:
                sim += 1
    return sim / total


def dim_reduce_sim(input_matrix):
    row_num = input_matrix.shape[0]
    sim = 0
    for row in range(row_num):
        if input_matrix[row][0] == input_matrix[row][1]:
            sim += 1
    return sim / row_num


def gen_random_R(input_len, sim_len):
    """
    Random matrix is needed for sketch-based client selection.

    Args:
        input_len (`int`):
            Input dimension.
        sim_len (`int`):
            Output dimension.  
    Returns:
        random_R (`list`):
            Random matrix.
    """

    random_R = []
    for i in range(sim_len):
        seq_list = np.arange(input_len)
        np.random.shuffle(seq_list)
        random_R.append(seq_list)
    return random_R


'''
def gap_statistic(data,max_k):
    optimalK = OptimalK(n_jobs=4, parallel_backend='joblib')
    n_clusters = optimalK(data, cluster_array=np.arange(1, max_k+1))
    return n_clusters
'''


def sse_statistic(X, max_k):
    sse = []
    for k in range(1, max_k + 1):
        kmeans = KMeans(n_clusters=k).fit(X)
        sse.append(kmeans.inertia_)
    diff = np.diff(sse)
    diff_r = diff[1:] / diff[:-1]
    k_opt = np.argmax(diff_r) + 2
    return k_opt


def gap_statistic(data, max_k):
    """
    FedPHE 风格的 cluster number 估计：
    - 每个客户端的一条 sketch 作为一个样本；
    - 用 gap statistic 求最优簇数；
    - 若第三方包不可用，则退回 SSE 近似。
    """
    data = np.asarray(data, dtype=float)
    if data.size == 0:
        return 1
    if data.ndim == 1:
        data = data.reshape(-1, 1)

    n_samples = int(data.shape[0])
    if n_samples < 2:
        return 1

    try:
        max_k = int(max_k)
    except Exception:
        max_k = 1
    max_k = max(1, min(max_k, n_samples))

    if max_k == 1:
        return 1

    cluster_array = np.arange(1, max_k + 1)

    if _HAS_GAP_STATISTIC and OptimalK is not None:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            try:
                optimalK = OptimalK(n_jobs=1, parallel_backend='joblib')
                n_clusters = optimalK(data, cluster_array=cluster_array)
                if n_clusters is not None:
                    return max(1, min(int(n_clusters), max_k))
            except Exception:
                pass

    try:
        k = int(sse_statistic(data, max_k))
        return max(1, min(k, max_k))
    except Exception:
        return 1


def _choose_cluster_representatives(clusters, train_weights, weights_clusters, priority_scores=None):
    n_clients = len(train_weights) if train_weights is not None else 0
    rep_num = [1] * n_clients
    selected_clients = []

    for _, indices in enumerate(clusters):
        if len(indices) == 0:
            continue

        candidate_ids = [int(i) for i in list(indices)]

        tmp_weights = [train_weights[i] for i in candidate_ids]
        tmp_list = list(candidate_ids)
        zipped = zip(tmp_weights, tmp_list)
        max_tuple = max(zipped, key=lambda x: x[0])
        best_client = max_tuple[1]

        rep_num[best_client] = len(candidate_ids)
        if weights_clusters != []:
            weights_clusters[best_client] = float(sum(float(train_weights[idx]) for idx in candidate_ids))
        selected_clients.append(best_client)

    return selected_clients, rep_num


def clusters_selection_L2(hash_mat, max_k, train_weights=[], weights_clusters=[], gamma=1.0, priority_scores=None, min_k=1):
    """
    FedPHE 一致版选端逻辑：

    1. 先用 gap statistic 决定簇数 G(hash_mat)；
    2. 再按论文 Algorithm 3 用 C = min(G(hash_mat), gamma * N) 做上界截断；
    3. 最后在每个簇内选择 1 个代表客户端。
    """
    hash_mat = np.asarray(hash_mat, dtype=float)
    n_clients = len(train_weights) if train_weights is not None else 0
    if hash_mat.size == 0 or n_clients == 0:
        selected_clients = list(range(n_clients))
        rep_num = [1] * n_clients
        return selected_clients, rep_num

    if hash_mat.ndim == 1:
        hash_mat = hash_mat.reshape(-1, 1)

    n_samples = int(hash_mat.shape[0])
    if n_samples < 1:
        selected_clients = list(range(n_clients))
        rep_num = [1] * n_clients
        return selected_clients, rep_num

    try:
        max_k = int(max_k)
    except Exception:
        max_k = n_samples
    max_k = max(1, min(max_k, n_samples))

    try:
        min_k = int(min_k)
    except Exception:
        min_k = 1
    min_k = max(1, min(min_k, max_k, n_samples))

    try:
        gamma = float(gamma)
    except Exception:
        gamma = 1.0
    gamma = max(0.0, gamma)

    k_opt = gap_statistic(hash_mat.astype(float), max_k)

    if gamma > 0.0:
        gamma_cap = max(1, int(np.ceil(gamma * n_samples)))
        k_opt = min(int(k_opt), gamma_cap)

    # [PATCH] Enforce a lower bound on the number of clusters/representatives.
    # This avoids 2-client selection degenerating into pairwise intersection when kgc_pkg_min_support=2.
    k_opt = max(int(k_opt), int(min_k))
    k_opt = max(1, min(int(k_opt), max_k, n_samples))
    clusters = jaccard_kmeans_clustering(hash_mat, k_opt)

    print("Num:{} ,Next round Selected clients:{}".format(k_opt, clusters))
    selected_clients, rep_num = _choose_cluster_representatives(
        clusters,
        train_weights,
        weights_clusters,
        priority_scores=priority_scores,
    )
    return selected_clients, rep_num

def client_selection(sampled_clients, labels, train_weights=[], weights_clusters=[]):
    unique_labels = np.unique(labels)
    selected_clients = []
    rep_num = [1] * len(train_weights)
    for label in unique_labels:
        indices = np.where(labels == label)[0]  # 找到属于当前标签的数据点索引
        retA = [i for i in indices if i in sampled_clients]
        if retA == []:
            continue
        else:
            client_index = np.random.choice(np.array(retA))

        if train_weights != []:
            rep_num[client_index] = len(indices)

        if train_weights != []:
            tmp = 0
            for idx in retA:
                tmp += train_weights[idx]
            weights_clusters[client_index] = tmp
        selected_clients.append(client_index)
    return selected_clients, rep_num