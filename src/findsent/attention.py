import numpy as np


def softmax(x):
    x = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(x)

    return e / np.sum(e, axis=-1, keepdims=True)


def self_attention(Q, K, V):
    d = K.shape[-1]
    score = (Q @ K.T) / np.sqrt(d)
    weight = softmax(score)
    output = weight @ V
    return output, weight
