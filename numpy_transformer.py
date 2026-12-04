"""Слой энкодера для плотных массивов с ручным вычислением градиентов на NumPy."""

import numpy as np

from numpy_mlp import Linear, ReLU


class Dropout:
    """При обучении Y = X * M / (1-p), где M ~ Bernoulli(1-p).

    В обратном проходе dL/dX = (dL/dY) * M / (1-p) с той же маской.
    В режиме eval получаем Y = X и dL/dX = dL/dY.
    """

    def __init__(self, probability, rng):
        self.probability = probability
        self.rng = rng

    def forward(self, x, training):
        self.scale = None
        if not training:
            return x
        keep = self.rng.random(x.shape) >= self.probability
        self.scale = keep.astype(x.dtype) / (1 - self.probability)
        return x * self.scale

    def backward(self, grad_output):
        if self.scale is None:
            return grad_output
        return grad_output * self.scale


class LayerNorm:
    """Нормализация каждой позиции по её признакам.

    H = (X - mean(X)) * R, где R = (var(X) + eps)**(-1/2) и Y = H * gamma + beta.
    Обозначим G = dL/dY и U = G * gamma. Средние считаются по признакам.
    dL/dX = R * (U - mean(U) - H * mean(U * H)).
    dL/dgamma = sum_rows(G * H), dL/dbeta = sum_rows(G).
    """

    def __init__(self, features, dtype, eps=1e-5):
        self.weight = np.ones(features, dtype=dtype)
        self.bias = np.zeros(features, dtype=dtype)
        self.eps = eps

    def forward(self, x):
        centered = x - x.mean(axis=-1, keepdims=True)
        variance = np.mean(centered ** 2, axis=-1, keepdims=True)
        self.inv_std = 1 / np.sqrt(variance + self.eps)
        self.normalized = centered * self.inv_std
        return self.normalized * self.weight + self.bias

    def backward(self, grad_output):
        features = self.weight.size
        self.dweight = (grad_output * self.normalized).reshape(-1, features).sum(axis=0)
        self.dbias = grad_output.reshape(-1, features).sum(axis=0)
        grad_normalized = grad_output * self.weight
        grad_mean = grad_normalized.mean(axis=-1, keepdims=True)
        grad_radial = (grad_normalized * self.normalized).mean(axis=-1, keepdims=True)
        return self.inv_std * (grad_normalized - grad_mean - self.normalized * grad_radial)


def additive_mask(mask, dtype):
    """Переводит True в -inf, а False в 0. Числовая маска прибавляется к оценкам."""
    if mask.dtype == np.bool_:
        return np.where(mask, -np.inf, 0).astype(dtype)
    if not np.issubdtype(mask.dtype, np.floating):
        raise TypeError("Attention masks must be boolean or floating point")
    return mask.astype(dtype, copy=False)


class SelfAttention:
    """Вычисляет внимание для каждой головы размерности d.

    S = Q @ K.T / sqrt(d), P = softmax(S), A = dropout(P), C = A @ V.
    Из dC получаем dA = dC @ V.T и dV = A.T @ dC. Проход через dropout даёт dP.
    dS = P * (dP - sum(dP * P, axis=-1, keepdims=True)).
    dQ = dS @ K / sqrt(d), dK = dS.T @ Q / sqrt(d).
    Входная проекция объединяет вклады Q, K и V в градиент по входу.
    Транспонирование выполняется по двум последним осям.
    """

    def __init__(self, d_model, nhead, rng, dtype):
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.scale = self.head_dim ** -0.5
        self.in_proj = Linear(d_model, 3 * d_model, rng, dtype)
        bound = (6 / (4 * d_model)) ** 0.5  # Xavier uniform for the packed QKV matrix.
        self.in_proj.weight[:] = rng.uniform(-bound, bound, self.in_proj.weight.shape)
        self.out_proj = Linear(d_model, d_model, rng, dtype)
        self.dropout = Dropout(0.1, rng)

    def _split_heads(self, x):
        seq, batch, _ = x.shape
        return x.reshape(seq, batch, self.nhead, self.head_dim).transpose(1, 2, 0, 3)

    def _merge_heads(self, x):
        batch, _, seq, _ = x.shape
        return x.transpose(2, 0, 1, 3).reshape(seq, batch, self.d_model)

    def forward(self, x, training, src_mask, padding_mask):
        qkv = np.split(self.in_proj.forward(x), 3, axis=-1)
        self.q, self.k, self.v = (self._split_heads(part) for part in qkv)
        scores = (self.q @ self.k.swapaxes(-1, -2)) * self.scale
        seq, batch, _ = x.shape
        if src_mask is not None:
            mask = additive_mask(src_mask, scores.dtype)
            if mask.shape == (batch * self.nhead, seq, seq):
                mask = mask.reshape(batch, self.nhead, seq, seq)
            elif mask.shape != (seq, seq):
                raise ValueError("src_mask must have shape (S, S) or (B * nhead, S, S)")
            scores += mask
        if padding_mask is not None:
            if padding_mask.shape != (batch, seq):
                raise ValueError("src_key_padding_mask must have shape (B, S)")
            scores += additive_mask(padding_mask, scores.dtype)[:, None, None, :]

        # An entirely masked row has zero attention and zero score gradient.
        row_max = scores.max(axis=-1, keepdims=True, initial=-np.inf)
        exp_scores = np.exp(scores - np.where(np.isneginf(row_max), 0, row_max))
        denominator = exp_scores.sum(axis=-1, keepdims=True)
        self.probabilities = exp_scores / np.where(denominator == 0, 1, denominator)
        self.attention_weights = self.dropout.forward(self.probabilities, training)
        context = self.attention_weights @ self.v
        return self.out_proj.forward(self._merge_heads(context))

    def backward(self, grad_output):
        grad_context = self._split_heads(self.out_proj.backward(grad_output))
        grad_weights = grad_context @ self.v.swapaxes(-1, -2)
        grad_v = self.attention_weights.swapaxes(-1, -2) @ grad_context
        grad_probabilities = self.dropout.backward(grad_weights)
        p = self.probabilities
        grad_scores = p * (grad_probabilities - (grad_probabilities * p).sum(axis=-1, keepdims=True))
        grad_q = (grad_scores @ self.k) * self.scale
        grad_k = (grad_scores.swapaxes(-1, -2) @ self.q) * self.scale
        grad_qkv = np.concatenate([self._merge_heads(g) for g in (grad_q, grad_k, grad_v)], axis=-1)
        return self.in_proj.backward(grad_qkv)


class TransformerEncoderLayer:
    """Слой энкодера с архитектурой PyTorch по умолчанию для плотных входов.

    H = norm1(X + dropout1(attention(X)))
    Y = norm2(H + dropout2(linear2(dropout(ReLU(linear1(H))))))

    В остаточной связи Z = X + F(X) обе ветви получают градиент dZ.
    Их вклады складываются по формуле dX = dZ + backward_F(dZ).
    """

    def __init__(self, d_model, nhead, *, seed=42, dtype=np.float32):
        if d_model <= 0 or nhead <= 0 or d_model % nhead:
            raise ValueError("d_model and nhead must be positive and d_model divisible by nhead")
        rng = np.random.default_rng(seed)
        self.training = True
        self.self_attn = SelfAttention(d_model, nhead, rng, dtype)
        self.linear1 = Linear(d_model, 2048, rng, dtype)
        self.linear2 = Linear(2048, d_model, rng, dtype)
        for layer in (self.linear1, self.linear2):
            bound = layer.weight.shape[1] ** -0.5
            layer.bias[:] = rng.uniform(-bound, bound, layer.bias.shape)
        self.activation = ReLU()
        self.dropout = Dropout(0.1, rng)
        self.dropout1 = Dropout(0.1, rng)
        self.dropout2 = Dropout(0.1, rng)
        self.norm1 = LayerNorm(d_model, dtype)
        self.norm2 = LayerNorm(d_model, dtype)

    def train(self, mode=True):
        self.training = mode
        return self

    def eval(self):
        return self.train(False)

    def forward(self, src, src_mask=None, src_key_padding_mask=None, is_causal=False):
        """Принимает массив формы (длина, батч, признаки) или (длина, признаки)."""
        if src.ndim not in (2, 3) or src.shape[-1] != self.self_attn.d_model:
            raise ValueError("Expected (S, B, d_model) or (S, d_model) input")
        if is_causal and src_mask is None:
            raise ValueError("Pass a causal src_mask when is_causal=True")
        self.unbatched = src.ndim == 2
        if self.unbatched:
            src = src[:, None, :]
            if src_key_padding_mask is not None:
                src_key_padding_mask = src_key_padding_mask[None, :]
        attended = self.self_attn.forward(src, self.training, src_mask, src_key_padding_mask)
        hidden = self.norm1.forward(src + self.dropout1.forward(attended, self.training))
        ff = self.activation.forward(self.linear1.forward(hidden))
        ff = self.linear2.forward(self.dropout.forward(ff, self.training))
        output = self.norm2.forward(hidden + self.dropout2.forward(ff, self.training))
        return output[:, 0, :] if self.unbatched else output

    def backward(self, grad_output):
        if self.unbatched:
            grad_output = grad_output[:, None, :]
        grad_residual2 = self.norm2.backward(grad_output)
        grad_ff = self.linear2.backward(self.dropout2.backward(grad_residual2))
        grad_ff = self.linear1.backward(self.activation.backward(self.dropout.backward(grad_ff)))
        grad_residual1 = self.norm1.backward(grad_residual2 + grad_ff)
        grad_attention = self.self_attn.backward(self.dropout1.backward(grad_residual1))
        grad_src = grad_residual1 + grad_attention
        return grad_src[:, 0, :] if self.unbatched else grad_src

    def _parameters(self):
        for attr in ("weight", "bias"):
            yield f"self_attn.in_proj_{attr}", self.self_attn.in_proj, attr
            yield f"self_attn.out_proj.{attr}", self.self_attn.out_proj, attr
            for name in ("linear1", "linear2", "norm1", "norm2"):
                yield f"{name}.{attr}", getattr(self, name), attr

    def load_state_dict(self, state):
        """Копирует массивы NumPy с именами параметров энкодера PyTorch."""
        parameters = {name: getattr(layer, attr) for name, layer, attr in self._parameters()}
        if state.keys() != parameters.keys():
            raise ValueError("State keys must match the encoder parameters")
        for name, parameter in parameters.items():
            if state[name].shape != parameter.shape:
                raise ValueError(f"Wrong shape for {name}: expected {parameter.shape}")
        for name, parameter in parameters.items():
            parameter[:] = state[name]

    def gradients(self):
        """Возвращает градиенты последнего обратного прохода по именам параметров."""
        return {name: getattr(layer, f"d{attr}") for name, layer, attr in self._parameters()}
