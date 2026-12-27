import numpy as np


def softmax(x):
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)

    return e / np.sum(e, axis=-1, keepdims=True)


def self_attention(Q, K, V, mask=None):
    d = K.shape[-1]
    score = (Q @ np.swapaxes(K, -2, -1)) / np.sqrt(d)
    if mask is not None:
        score = np.where(mask, score, -np.inf)
    weight = softmax(score)
    output = weight @ V
    return output, weight


def causal_mask(seq_length):
    return np.tril(np.ones((seq_length, seq_length), dtype=bool))


def split_head(x, h):
    n, d_model = x.shape  # lấy ra được tokens và chiều
    d_k = d_model // h  # lây ra chiều khi đã chia cho heads
    x = x.reshape(
        n, h, d_k
    )  # từ (tokens, dimension) reshape lại (tokens, head, dimension)
    return x.transpose(1, 0, 2)  # sau đó là transpose lại


def combine_head(x):
    h, n, d_k = x.shape
    d_model = h * d_k
    x = x.transpose(1, 0, 2)
    return x.reshape(n, d_model)


def multi_head_attention(Q, K, V, W_output, h, mask=None):
    output, weights = self_attention(
        split_head(Q, h), split_head(K, h), split_head(V, h), mask
    )

    output = combine_head(output)
    output = output @ W_output
    return output, weights
