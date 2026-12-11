"""Fashion-MNIST 六个数学模块与完整识别流程。直接运行本文件可训练、校验并生成全部实验结果。"""

import argparse
import gzip
import hashlib
import json
import platform
import struct
from pathlib import Path

import matplotlib
import numpy as np
import sklearn
from sklearn import config_context
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
CLASS_NAMES = (
    "T恤", "裤子", "套头衫", "连衣裙", "外套",
    "凉鞋", "衬衫", "运动鞋", "包", "短靴",
)
IDX_MD5 = {
    "train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
    "train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
    "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
    "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310",
}
SEED = 42
PCA_DIMS = (2, 16, 64, 128)
MODEL_PCS = 64
LEARNING_RATES = (0.03, 0.1, 0.3)
BATCH_SIZE = 256
MAX_EPOCHS = 32
L2 = 1e-4
NEIGHBORS = 5
MLP_HIDDEN = 256
MLP_LR = 0.1
MLP_MOMENTUM = 0.9
MLP_EPOCHS = 32


def read_idx(data_dir, filename, shape):
    """校验官方文件，核对 IDX 文件头后读取 uint8 数组。"""
    path = data_dir / filename
    if not path.is_file():
        raise FileNotFoundError(f"缺少官方文件 {path}，下载说明见 README.txt")
    payload = path.read_bytes()
    if hashlib.md5(payload).hexdigest() != IDX_MD5[filename]:
        raise ValueError(f"官方 MD5 校验失败：{path}")
    decoded = gzip.decompress(payload)
    magic, *dimensions = struct.unpack_from(f">{1 + len(shape)}I", decoded)
    if magic != 0x0800 + len(shape) or tuple(dimensions) != shape:
        raise ValueError(f"IDX 文件头与预期维度不符：{path}")
    return np.frombuffer(decoded, dtype=np.uint8, offset=4 * (1 + len(shape))).reshape(shape)


def load_data(data_dir):
    """缩放灰度值，将官方训练集分层拆分为拟合和验证两部分。"""
    train_images = read_idx(data_dir, "train-images-idx3-ubyte.gz", (60_000, 28, 28))
    train_labels = read_idx(data_dir, "train-labels-idx1-ubyte.gz", (60_000,))
    test_images = read_idx(data_dir, "t10k-images-idx3-ubyte.gz", (10_000, 28, 28))
    test_labels = read_idx(data_dir, "t10k-labels-idx1-ubyte.gz", (10_000,))
    train_idx, val_idx = train_test_split(
        np.arange(len(train_labels)), test_size=6_000, stratify=train_labels, random_state=SEED
    )

    def pixels(images):
        return images.reshape(-1, 784).astype(np.float32) / np.float32(255)

    return (
        pixels(train_images[train_idx]), train_labels[train_idx],
        pixels(train_images[val_idx]), train_labels[val_idx],
        pixels(test_images), test_labels,
    )


def standardization_statistics(x_train, x_val):
    """独立核对 Z-score 标准化，统计量只从训练像素估计。"""
    chunk_size = 4096
    scaler = StandardScaler()
    for start in range(0, len(x_train), chunk_size):
        scaler.partial_fit(x_train[start:start + chunk_size])

    train_stats = StandardScaler()
    for start in range(0, len(x_train), chunk_size):
        train_stats.partial_fit(scaler.transform(x_train[start:start + chunk_size]))

    z_val = scaler.transform(x_val)
    constant = scaler.var_ == 0
    nonconstant = ~constant
    return {
        "nonconstant_columns": int(nonconstant.sum()),
        "constant_columns": int(constant.sum()),
        "train_mean_abs_max": float(np.max(np.abs(train_stats.mean_), initial=0.0)),
        "train_std_max_error": float(np.max(np.abs(np.sqrt(train_stats.var_[nonconstant]) - 1), initial=0.0)),
        "validation_mean_abs_median": (
            float(np.median(np.abs(z_val.mean(axis=0, dtype=np.float64)[nonconstant])))
            if nonconstant.any() else None
        ),
        "validation_std_median": (
            float(np.median(z_val.std(axis=0, dtype=np.float64)[nonconstant]))
            if nonconstant.any() else None
        ),
        "validation_nonzero_const_columns": int(np.count_nonzero(np.any(z_val[:, constant] != 0, axis=0))),
    }


def extract_hog_features(x_flat, cell=4, bins=9):
    """纯 NumPy 提取局部方向梯度直方图（7×7 网格 × 9 方向 = 441 维），突出领口/袖型等边缘轮廓。"""
    imgs = x_flat.reshape(-1, 28, 28)
    gx = np.zeros_like(imgs)
    gy = np.zeros_like(imgs)
    gx[:, :, 1:-1] = imgs[:, :, 2:] - imgs[:, :, :-2]
    gy[:, 1:-1, :] = imgs[:, 2:, :] - imgs[:, :-2, :]
    mag = np.hypot(gx, gy)
    ang = np.mod(np.arctan2(gy, gx), np.pi)
    bin_idx = np.floor(ang / np.pi * bins).astype(np.int32) % bins

    n_cells = 28 // cell
    mag_c = mag.reshape(-1, n_cells, cell, n_cells, cell)
    bin_c = bin_idx.reshape(-1, n_cells, cell, n_cells, cell)
    hog = np.empty((len(x_flat), n_cells, n_cells, bins), dtype=np.float32)
    for b in range(bins):
        hog[:, :, :, b] = np.where(bin_c == b, mag_c, 0.0).sum(axis=(2, 4))
    hog = hog.reshape(len(x_flat), -1)
    norms = np.linalg.norm(hog, axis=1, keepdims=True) + np.float32(1e-6)
    return hog / norms


def l2_normalize_rows(features):
    """按样本行做 L2 归一化，便于将不同尺度特征拼接用于余弦近邻与分类器。"""
    norms = np.linalg.norm(features, axis=1, keepdims=True) + np.float32(1e-6)
    return features / norms


def retrieve(x_train, x_val, y_val):
    """同一个验证查询，分别按欧氏距离与余弦相似度检索训练库。"""
    query = int(np.flatnonzero(y_val == 6)[0])
    q = x_val[query]
    euclidean = np.linalg.norm(x_train - q, axis=1)
    denominator = np.linalg.norm(x_train, axis=1) * np.linalg.norm(q)
    cosine = np.divide(
        x_train @ q, denominator, out=np.zeros_like(denominator), where=denominator > 0
    )
    return query, (
        (np.argsort(euclidean, kind="stable")[:4], euclidean),
        (np.argsort(-cosine, kind="stable")[:4], cosine),
    )


def reconstruct(z, pca, k):
    """从前 k 个主成分恢复到缩放后的像素空间。"""
    return z[:, :k] @ pca.components_[:k] + pca.mean_


def pca_statistics(pca, z_val, x_val):
    result = []
    for k in PCA_DIMS:
        residual = reconstruct(z_val, pca, k) - x_val
        result.append({
            "k": k,
            "cumulative_variance": float(pca.explained_variance_ratio_[:k].sum()),
            "validation_mse": float(np.mean(residual ** 2, dtype=np.float64)),
        })
    return result


def softmax_terms(scores, labels):
    """逐行平移后计算 softmax 概率与平均交叉熵。"""
    shifted = scores - scores.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    normalizers = exponentials.sum(axis=1, keepdims=True)
    nll = np.log(normalizers[:, 0]) - shifted[np.arange(len(labels)), labels]
    return exponentials / normalizers, float(nll.mean(dtype=np.float64))


def softmax_gradient(x, y, weights, bias, l2):
    residual, _ = softmax_terms(x @ weights + bias, y)
    residual[np.arange(len(y)), y] -= 1
    return x.T @ residual / len(y) + l2 * weights, residual.mean(axis=0)


def softmax_gradient_check():
    """在小矩阵上用中心差分检查权重和偏置的解析梯度。"""
    rng = np.random.default_rng(SEED)
    x = rng.normal(size=(7, 4))
    y = rng.integers(0, 3, size=len(x))
    theta = rng.normal(scale=0.2, size=(5, 3))

    def objective(parameters):
        weights, bias = parameters[:-1], parameters[-1]
        _, cross_entropy = softmax_terms(x @ weights + bias, y)
        return cross_entropy + L2 * np.sum(weights ** 2) / 2

    weights_grad, bias_grad = softmax_gradient(x, y, theta[:-1], theta[-1], L2)
    analytic = np.vstack((weights_grad, bias_grad))
    numerical = np.empty_like(analytic)
    step = 1e-5
    for position in np.ndindex(theta.shape):
        delta = np.zeros_like(theta)
        delta[position] = step
        numerical[position] = (objective(theta + delta) - objective(theta - delta)) / (2 * step)
    return float(np.max(np.abs(numerical - analytic)))


def fit_softmax(x_train, y_train, x_val, y_val, learning_rate, epochs):
    """小批量梯度下降。保留验证交叉熵最小的检查点。"""
    rng = np.random.default_rng(SEED)
    weights = np.zeros((x_train.shape[1], len(CLASS_NAMES)), dtype=np.float32)
    bias = np.zeros(len(CLASS_NAMES), dtype=np.float32)
    _, initial_loss = softmax_terms(x_val @ weights + bias, y_val)
    history = [{"epoch": 0, "train_ce": initial_loss, "val_ce": initial_loss}]
    best_checkpoint = (initial_loss, 0, weights.copy(), bias.copy())

    for epoch in range(1, epochs + 1):
        shuffled = rng.permutation(len(y_train))
        for start in range(0, len(y_train), BATCH_SIZE):
            batch = shuffled[start:start + BATCH_SIZE]
            grad_w, grad_b = softmax_gradient(x_train[batch], y_train[batch], weights, bias, L2)
            weights -= learning_rate * grad_w
            bias -= learning_rate * grad_b
        _, train_ce = softmax_terms(x_train @ weights + bias, y_train)
        _, val_ce = softmax_terms(x_val @ weights + bias, y_val)
        history.append({"epoch": epoch, "train_ce": train_ce, "val_ce": val_ce})
        if val_ce < best_checkpoint[0]:
            best_checkpoint = (val_ce, epoch, weights.copy(), bias.copy())

    return {
        "learning_rate": learning_rate,
        "history": history,
        "best_checkpoint": best_checkpoint,
        "last_checkpoint": (weights, bias),
    }


def predict_softmax(x, weights, bias):
    return np.argmax(x @ weights + bias, axis=1)


def mlp_forward_gradients(x, y, w1, b1, w2, b2, l2):
    """手写两层 ReLU + Softmax 网络前向传播与反向传播梯度。"""
    h_pre = x @ w1 + b1
    h = np.maximum(0, h_pre)
    probs, ce = softmax_terms(h @ w2 + b2, y)
    loss = ce + 0.5 * l2 * float(np.sum(w1 ** 2, dtype=np.float64) + np.sum(w2 ** 2, dtype=np.float64))

    d_scores = probs
    d_scores[np.arange(len(y)), y] -= 1
    d_scores /= len(y)

    grad_w2 = h.T @ d_scores + l2 * w2
    grad_b2 = d_scores.sum(axis=0)
    d_hidden = d_scores @ w2.T
    d_hidden[h_pre <= 0] = 0
    grad_w1 = x.T @ d_hidden + l2 * w1
    grad_b1 = d_hidden.sum(axis=0)
    return loss, (grad_w1, grad_b1, grad_w2, grad_b2)


def mlp_gradient_check():
    """在 float64 小矩阵上用中心差分验证两层 MLP 反向传播解析梯度。"""
    rng = np.random.default_rng(SEED)
    x = rng.normal(size=(6, 5))
    y = rng.integers(0, 3, size=len(x))
    w1 = rng.normal(scale=0.3, size=(5, 4))
    b1 = rng.normal(loc=0.5, scale=0.1, size=4)
    w2 = rng.normal(scale=0.3, size=(4, 3))
    b2 = rng.normal(scale=0.1, size=3)

    _, grads = mlp_forward_gradients(x, y, w1, b1, w2, b2, L2)
    params = [w1, b1, w2, b2]

    def objective():
        return mlp_forward_gradients(x, y, w1, b1, w2, b2, L2)[0]

    max_err = 0.0
    step = 1e-5
    for p, g in zip(params, grads):
        for idx in np.ndindex(p.shape):
            orig = p[idx]
            p[idx] = orig + step
            f_plus = objective()
            p[idx] = orig - step
            f_minus = objective()
            p[idx] = orig
            num = (f_plus - f_minus) / (2 * step)
            max_err = max(max_err, abs(float(num - g[idx])))
    return max_err


def fit_mlp(x_train, y_train, x_val, y_val, hidden=MLP_HIDDEN, lr=MLP_LR,
            momentum=MLP_MOMENTUM, l2=L2, epochs=MLP_EPOCHS):
    """手写动量小批量梯度下降训练两层 MLP，按验证准确率选出最优检查点。"""
    rng = np.random.default_rng(SEED)
    d = x_train.shape[1]
    c = len(CLASS_NAMES)
    w1 = rng.normal(0.0, np.sqrt(2.0 / d), size=(d, hidden)).astype(np.float32)
    b1 = np.zeros(hidden, dtype=np.float32)
    w2 = rng.normal(0.0, np.sqrt(2.0 / hidden), size=(hidden, c)).astype(np.float32)
    b2 = np.zeros(c, dtype=np.float32)
    vw1, vb1 = np.zeros_like(w1), np.zeros_like(b1)
    vw2, vb2 = np.zeros_like(w2), np.zeros_like(b2)

    history = []
    best_checkpoint = (-1.0, float("inf"), 0, (w1.copy(), b1.copy(), w2.copy(), b2.copy()))

    for epoch in range(1, epochs + 1):
        perm = rng.permutation(len(y_train))
        for start in range(0, len(y_train), BATCH_SIZE):
            idx = perm[start:start + BATCH_SIZE]
            _, (gw1, gb1, gw2, gb2) = mlp_forward_gradients(x_train[idx], y_train[idx], w1, b1, w2, b2, l2)
            vw2 = momentum * vw2 - lr * gw2
            vb2 = momentum * vb2 - lr * gb2
            vw1 = momentum * vw1 - lr * gw1
            vb1 = momentum * vb1 - lr * gb1
            w2 += vw2
            b2 += vb2
            w1 += vw1
            b1 += vb1

        val_scores = np.maximum(0, x_val @ w1 + b1) @ w2 + b2
        _, val_ce = softmax_terms(val_scores, y_val)
        val_acc = accuracy_score(y_val, np.argmax(val_scores, axis=1))
        tr_scores = np.maximum(0, x_train @ w1 + b1) @ w2 + b2
        _, train_ce = softmax_terms(tr_scores, y_train)
        history.append({"epoch": epoch, "train_ce": train_ce, "val_ce": val_ce, "val_accuracy": val_acc})
        if (val_acc, -val_ce) > (best_checkpoint[0], -best_checkpoint[1]):
            best_checkpoint = (val_acc, val_ce, epoch, (w1.copy(), b1.copy(), w2.copy(), b2.copy()))

    return {"history": history, "best_checkpoint": best_checkpoint}


def predict_mlp(x, params):
    w1, b1, w2, b2 = params
    scores = np.maximum(0, x @ w1 + b1) @ w2 + b2
    shifted = scores - scores.max(axis=1, keepdims=True)
    probs = np.exp(shifted)
    probs /= probs.sum(axis=1, keepdims=True)
    return np.argmax(scores, axis=1), probs


def predict_images(images_uint8_or_float, model_path=ROOT / "best_model.npz"):
    """接收单张或批量图像，输出预测标签索引、类别名称与各类概率。"""
    arr = np.asarray(images_uint8_or_float)
    if arr.shape in ((28, 28), (784,)):
        arr = arr[None, ...]
    is_image_batch = arr.ndim == 3 and arr.shape[1:] == (28, 28)
    is_flat_batch = arr.ndim == 2 and arr.shape[1] == 784
    if not (is_image_batch or is_flat_batch) or len(arr) == 0:
        raise ValueError("图像形状应为 (28, 28)、(784,)、(N, 28, 28) 或 (N, 784)，且 N 大于 0")

    flat = arr.reshape(-1, 784).astype(np.float32, copy=False)
    pixel_max = flat.max()
    if not np.isfinite(flat).all() or flat.min() < 0 or pixel_max > 255:
        raise ValueError("像素值必须有限且位于 [0, 255]")
    # 整数始终表示原始灰度；浮点还支持已经缩放到 [0, 1] 的像素。
    if np.issubdtype(arr.dtype, np.integer) or pixel_max > 1:
        flat = flat / np.float32(255)
    fused = np.hstack([flat, extract_hog_features(flat)])
    with np.load(model_path) as data:
        params = (data["w1"], data["b1"], data["w2"], data["b2"])
    pred_ids, probs = predict_mlp(fused, params)
    return pred_ids, [CLASS_NAMES[i] for i in pred_ids], probs


def sample_learning_curve(x_train, y_train, x_val, y_val, best_run):
    """固定已选超参数，仅改变拟合样本量；绘制训练与验证准确率。"""
    _, epochs, best_weights, best_bias = best_run["best_checkpoint"]
    curve = []
    for size in (5_400, 18_000, len(y_train)):
        if size == len(y_train):
            subset, labels = x_train, y_train
            weights, bias = best_weights, best_bias
        else:
            indices, _ = train_test_split(
                np.arange(len(y_train)), train_size=size, stratify=y_train, random_state=SEED
            )
            subset, labels = x_train[indices], y_train[indices]
            fit = fit_softmax(subset, labels, x_val, y_val, best_run["learning_rate"], epochs)
            weights, bias = fit["last_checkpoint"]
        curve.append({
            "n": size,
            "train_accuracy": accuracy_score(labels, predict_softmax(subset, weights, bias)),
            "validation_accuracy": accuracy_score(y_val, predict_softmax(x_val, weights, bias)),
        })
    return curve


def run():
    """运行完整流程，保存最优模型权重并生成图表与实测统计。"""
    from fashion_plots import render_figures

    figures = ROOT / "figures"
    figures.mkdir(exist_ok=True)
    with threadpool_limits(limits=4), config_context(working_memory=96):
        x_train, y_train, x_val, y_val, x_test, y_test = load_data(ROOT / "data")
        standardization = standardization_statistics(x_train, x_val)
        query, retrieved = retrieve(x_train, x_val, y_val)
        pca = PCA(n_components=PCA_DIMS[-1], svd_solver="randomized", iterated_power=4, random_state=SEED)
        pca.fit(x_train)
        z_train, z_val = pca.transform(x_train), pca.transform(x_val)
        pca_rows = pca_statistics(pca, z_val, x_val)
        example_ids = [np.flatnonzero(y_val == category)[0] for category in (2, 6, 9)]
        examples = [x_val[example_ids]] + [reconstruct(z_val[example_ids], pca, k) for k in PCA_DIMS]
        orthogonality_error = float(np.max(np.abs(
            pca.components_ @ pca.components_.T - np.eye(PCA_DIMS[-1])
        )))
        assert orthogonality_error < 1e-4
        print("已完成数据校验、距离检索和 PCA。", flush=True)

        grad_error = softmax_gradient_check()
        assert grad_error < 1e-7
        runs = []
        for lr in LEARNING_RATES:
            fit = fit_softmax(x_train, y_train, x_val, y_val, lr, MAX_EPOCHS)
            runs.append(fit)
            print(f"Softmax 学习率 {lr:g}，最低验证交叉熵 {fit['best_checkpoint'][0]:.4f}", flush=True)
        best_run = min(runs, key=lambda item: item["best_checkpoint"][0])
        best_loss, best_epoch, weights, bias = best_run["best_checkpoint"]
        curve = sample_learning_curve(x_train, y_train, x_val, y_val, best_run)

        hog_train = extract_hog_features(x_train)
        hog_val = extract_hog_features(x_val)
        hog_test = extract_hog_features(x_test)
        print(f"已提取局部梯度特征（HOG）：{hog_train.shape[1]} 维。", flush=True)

        mlp_grad_error = mlp_gradient_check()
        assert mlp_grad_error < 1e-7
        fused_train = np.hstack([x_train, hog_train])
        fused_val = np.hstack([x_val, hog_val])
        fused_test = np.hstack([x_test, hog_test])
        mlp_fit = fit_mlp(fused_train, y_train, fused_val, y_val)
        mlp_val_acc, mlp_val_ce, mlp_best_epoch, mlp_params = mlp_fit["best_checkpoint"]
        print(f"手写两层 MLP（像素+HOG）第 {mlp_best_epoch} 轮验证准确率 {mlp_val_acc:.4f}", flush=True)

        np.savez_compressed(
            ROOT / "best_model.npz",
            w1=mlp_params[0], b1=mlp_params[1], w2=mlp_params[2], b2=mlp_params[3],
        )

        k = MODEL_PCS
        pca_hog_train = np.hstack([l2_normalize_rows(z_train[:, :k]), hog_train])
        pca_hog_val = np.hstack([l2_normalize_rows(z_val[:, :k]), hog_val])
        z_test = pca.transform(x_test)
        pca_hog_test = np.hstack([l2_normalize_rows(z_test[:, :k]), hog_test])

        fit_models = [
            ("分层随机基线", DummyClassifier(strategy="stratified", random_state=SEED),
             x_train[:, :1], x_val[:, :1], x_test[:, :1]),
            ("PCA 64 + 高斯朴素贝叶斯", GaussianNB(var_smoothing=1e-9),
             z_train[:, :k], z_val[:, :k], z_test[:, :k]),
            ("PCA 64 + 5-NN（欧氏）",
             KNeighborsClassifier(n_neighbors=NEIGHBORS, algorithm="brute", metric="euclidean"),
             z_train[:, :k], z_val[:, :k], z_test[:, :k]),
            ("PCA 64 + 5-NN（余弦）",
             KNeighborsClassifier(n_neighbors=NEIGHBORS, algorithm="brute", metric="cosine"),
             z_train[:, :k], z_val[:, :k], z_test[:, :k]),
            ("PCA 64 + 局部梯度 + 5-NN（余弦）",
             KNeighborsClassifier(n_neighbors=NEIGHBORS, algorithm="brute", metric="cosine"),
             pca_hog_train, pca_hog_val, pca_hog_test),
        ]

        validation_predictions = {}
        test_predictions = {}
        for label, model, tr_f, va_f, te_f in fit_models:
            model.fit(tr_f, y_train)
            validation_predictions[label] = model.predict(va_f)
            test_predictions[label] = model.predict(te_f)
            print(f"评估完成：{label}", flush=True)

        softmax_label = "像素 + 自编 Softmax"
        validation_predictions[softmax_label] = predict_softmax(x_val, weights, bias)
        test_predictions[softmax_label] = predict_softmax(x_test, weights, bias)

        mlp_label = "像素 + 局部梯度 + 自编两层 MLP"
        validation_predictions[mlp_label], _ = predict_mlp(fused_val, mlp_params)
        test_predictions[mlp_label], _ = predict_mlp(fused_test, mlp_params)

        val_accuracy = {label: accuracy_score(y_val, pred) for label, pred in validation_predictions.items()}
        confusion_model = max(val_accuracy, key=val_accuracy.get)

        rows = [
            {
                "label": label,
                "validation_accuracy": val_accuracy[label],
                "test_accuracy": accuracy_score(y_test, pred),
                "test_macro_f1": f1_score(y_test, pred, average="macro"),
            }
            for label, pred in test_predictions.items()
        ]
        cm = confusion_matrix(y_test, test_predictions[confusion_model], labels=np.arange(len(CLASS_NAMES)))
        off_diagonal = [
            {"true_label": CLASS_NAMES[i], "pred_label": CLASS_NAMES[j], "count": int(cm[i, j])}
            for i, j in np.ndindex(cm.shape) if i != j and cm[i, j]
        ]
        off_diagonal.sort(key=lambda entry: -entry["count"])

        # 对比 PCA 64 + 余弦 5-NN 与像素 + 局部梯度 MLP 在易混类别上的召回率。
        base_label = "PCA 64 + 5-NN（余弦）"
        class_ids = np.arange(len(CLASS_NAMES))
        base_cm = confusion_matrix(y_test, test_predictions[base_label], labels=class_ids)
        mlp_cm = confusion_matrix(y_test, test_predictions[mlp_label], labels=class_ids)
        base_recalls = (np.diag(base_cm) / base_cm.sum(axis=1)).tolist()
        mlp_recalls = (np.diag(mlp_cm) / mlp_cm.sum(axis=1)).tolist()
        best_recalls = (np.diag(cm) / cm.sum(axis=1)).tolist()
        focus_indices = [0, 2, 4, 6]  # T恤, 套头衫, 外套, 衬衫
        recall_comparison = [
            {
                "class_name": CLASS_NAMES[idx],
                "baseline_recall": base_recalls[idx],
                "mlp_hog_recall": mlp_recalls[idx],
                "delta": mlp_recalls[idx] - base_recalls[idx],
            }
            for idx in focus_indices
        ]

        render_figures(
            figures, CLASS_NAMES, SEED, x_train, y_train, x_val, y_val, query, retrieved, z_val, examples,
            pca_rows, runs, best_run, curve, cm, confusion_model, recall_comparison, rows,
        )

    metrics = {
        "versions": {
            "python": platform.python_version(), "numpy": np.__version__,
            "scikit-learn": sklearn.__version__, "matplotlib": matplotlib.__version__,
        },
        "seed": SEED,
        "shapes": {name: list(x.shape) for name, x in (
            ("train", x_train), ("validation", x_val), ("test", x_test),
        )},
        "class_names": CLASS_NAMES,
        "class_counts": {name: np.bincount(y, minlength=len(CLASS_NAMES)).tolist() for name, y in (
            ("train", y_train), ("validation", y_val), ("test", y_test),
        )},
        "standardization": standardization,
        "pca": pca_rows,
        "pca_orthogonality_max_error": orthogonality_error,
        "softmax": {
            "best_lr": best_run["learning_rate"], "best_epoch": best_epoch,
            "initial_val_loss": best_run["history"][0]["val_ce"],
            "best_val_loss": best_loss, "gradient_check_max_error": grad_error,
            "batch_size": BATCH_SIZE, "l2": L2,
            "runs": [{"learning_rate": fit["learning_rate"], "history": fit["history"]} for fit in runs],
        },
        "mlp": {
            "hidden": MLP_HIDDEN, "lr": MLP_LR, "momentum": MLP_MOMENTUM,
            "l2": L2, "epochs": MLP_EPOCHS, "hog_dim": int(hog_train.shape[1]),
            "best_epoch": mlp_best_epoch, "best_val_accuracy": mlp_val_acc,
            "best_val_loss": mlp_val_ce, "gradient_check_max_error": mlp_grad_error,
            "history": mlp_fit["history"],
        },
        "learning_curve": curve,
        "models": rows,
        "confusions": off_diagonal[:5],
        "confusion_model": confusion_model,
        "confusion_matrix": cm.tolist(),
        "confusion_model_recalls": best_recalls,
        "recall_comparison": recall_comparison,
    }
    (ROOT / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return metrics


if __name__ == "__main__":
    import pprint

    parser = argparse.ArgumentParser(description="Fashion-MNIST 数学基础实验与推理")
    parser.add_argument("--demo-predict", type=int, default=0,
                        help="加载已保存的 best_model.npz 对官方测试集前 N 张样本做推理演示")
    args = parser.parse_args()
    if args.demo_predict > 0:
        _, _, _, _, x_test, y_test = load_data(ROOT / "data")
        n = min(args.demo_predict, len(x_test))
        pred_ids, pred_names, probs = predict_images(x_test[:n])
        for i in range(n):
            print(f"样本 {i}: 真实={CLASS_NAMES[y_test[i]]} | 预测={pred_names[i]} (置信度 {probs[i, pred_ids[i]]:.2%})")
    else:
        pprint.pp(run()["models"], sort_dicts=False)
