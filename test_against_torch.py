"""Проверки прямого и ручного обратного проходов NumPy по эталону PyTorch."""

import unittest
from unittest.mock import Mock

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from numpy_mlp import Linear, MLP, MSELoss, ReLU
from numpy_transformer import TransformerEncoderLayer


def assert_matches(actual, expected, name):
    expected = expected.detach().numpy()
    rtol, atol = (3e-5, 3e-6) if expected.dtype == np.float32 else (1e-8, 1e-10)
    np.testing.assert_allclose(actual, expected, rtol=rtol, atol=atol, err_msg=name)


def copy_linear(layer, reference):
    layer.weight[:] = reference.weight.detach().numpy()
    layer.bias[:] = reference.bias.detach().numpy()


def check_linear_gradients(layer, reference):
    assert_matches(layer.dweight, reference.weight.grad, "weight gradient")
    assert_matches(layer.dbias, reference.bias.grad, "bias gradient")


class TestMLP(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(123)
        self.rng = np.random.default_rng(123)

    def test_01_linear(self):
        """Сверяет выход Linear и градиенты по входу, весам и смещению."""
        reference = torch.nn.Linear(5, 4, dtype=torch.float64)
        layer = Linear(5, 4, self.rng, np.float64)
        copy_linear(layer, reference)
        x = self.rng.normal(size=(2, 3, 5))
        torch_x = torch.tensor(x, requires_grad=True)
        grad = self.rng.normal(size=(2, 3, 4))
        torch_y = reference(torch_x)
        torch_y.backward(torch.from_numpy(grad))
        assert_matches(layer.forward(x), torch_y, "Linear output")
        assert_matches(layer.backward(grad), torch_x.grad, "Linear input gradient")
        check_linear_gradients(layer, reference)

    def test_02_relu_including_zero(self):
        """Сверяет выход и градиент ReLU на отрицательном, нулевом и положительном входе."""
        x = np.array([[-2.0, 0.0, 3.0]])
        grad = np.array([[0.5, 3.0, -4.0]])
        torch_x = torch.tensor(x, requires_grad=True)
        torch_y = torch.nn.ReLU()(torch_x)
        torch_y.backward(torch.from_numpy(grad))
        relu = ReLU()
        assert_matches(relu.forward(x), torch_y, "ReLU output")
        assert_matches(relu.backward(grad), torch_x.grad, "ReLU gradient")

    def test_03_mse_reduces_over_all_elements(self):
        """Проверяет усреднение MSE по всем элементам и градиент по предсказаниям."""
        prediction = self.rng.normal(size=(3, 10))
        target = np.eye(10)[[2, 5, 7]]
        torch_prediction = torch.tensor(prediction, requires_grad=True)
        torch_loss = torch.nn.MSELoss()(torch_prediction, torch.from_numpy(target))
        torch_loss.backward(torch.tensor(-0.7, dtype=torch.float64))
        mse = MSELoss()
        assert_matches(mse.forward(prediction, target), torch_loss, "MSE value")
        assert_matches(mse.backward(-0.7), torch_prediction.grad, "MSE prediction gradient")

    def test_04_mlp_with_mse_and_sgd_step(self):
        """Сверяет предсказания, MSE, градиенты и параметры после шага SGD."""
        reference = torch.nn.Sequential(
            torch.nn.Linear(784, 128, dtype=torch.float64),
            torch.nn.ReLU(),
            torch.nn.Linear(128, 10, dtype=torch.float64),
        )
        model = MLP(dtype=np.float64)
        pairs = ((model.linear1, reference[0]), (model.linear2, reference[2]))
        for layer, torch_layer in pairs:
            copy_linear(layer, torch_layer)

        x = self.rng.uniform(0, 1, (4, 784))
        target = np.eye(10)[[1, 4, 8, 2]]
        torch_x = torch.tensor(x, requires_grad=True)
        torch_y = reference(torch_x)
        torch_loss = torch.nn.MSELoss()(torch_y, torch.from_numpy(target))
        torch_loss.backward()

        y = model.forward(x)
        loss = MSELoss()
        assert_matches(y, torch_y, "MLP output")
        assert_matches(loss.forward(y, target), torch_loss, "MLP loss")
        assert_matches(model.backward(loss.backward()), torch_x.grad, "MLP input gradient")
        for layer, torch_layer in pairs:
            check_linear_gradients(layer, torch_layer)

        torch.optim.SGD(reference.parameters(), lr=0.2).step()
        model.step(0.2)
        for layer, torch_layer in pairs:
            assert_matches(layer.weight, torch_layer.weight, "weight after SGD step")
            assert_matches(layer.bias, torch_layer.bias, "bias after SGD step")


class TestTransformerEncoderLayer(unittest.TestCase):
    """Сравнение энкодера на NumPy с TransformerEncoderLayer из PyTorch."""

    def setUp(self):
        torch.manual_seed(123)
        self.rng = np.random.default_rng(123)

    def compare_encoder(self, shape, *, dtype=np.float64, training=False, nontrivial_affine=False, **kwargs):
        """Сверяет выход слоя, градиент по входу и градиенты всех параметров."""
        seq, features = shape[0], shape[-1]
        heads = 3
        torch_dtype = torch.from_numpy(np.empty((), dtype=dtype)).dtype
        reference = torch.nn.TransformerEncoderLayer(features, heads, dtype=torch_dtype)
        reference.train(training)
        if nontrivial_affine:
            # Масштабы, отличные от 1, проверяют учёт каждого признака в LayerNorm.backward.
            with torch.no_grad():
                for norm in (reference.norm1, reference.norm2):
                    norm.weight.uniform_(0.5, 1.5)
                    norm.bias.uniform_(-0.2, 0.2)
                reference.self_attn.in_proj_bias.uniform_(-0.2, 0.2)
                reference.self_attn.out_proj.bias.uniform_(-0.2, 0.2)

        encoder = TransformerEncoderLayer(features, heads, dtype=dtype).train(training)
        encoder.load_state_dict({name: value.numpy() for name, value in reference.state_dict().items()})
        x = self.rng.normal(size=shape).astype(dtype)
        grad = self.rng.normal(size=shape).astype(dtype)
        torch_x = torch.tensor(x, requires_grad=True)
        torch_kwargs = {
            name: torch.from_numpy(value) if isinstance(value, np.ndarray) else value
            for name, value in kwargs.items()
        }

        if training:
            # Воспроизводим четыре маски dropout из прямого прохода PyTorch на CPU.
            # Передаём NumPy только маски, а выходы обе версии вычисляют отдельно.
            with torch.random.fork_rng(devices=[]), sdpa_kernel(SDPBackend.MATH):
                rng_before = torch.random.get_rng_state()
                torch_y = reference(torch_x, **torch_kwargs)
                rng_after = torch.random.get_rng_state()
                torch.random.set_rng_state(rng_before)
                dropout_shapes = (
                    (shape[1], heads, seq, seq), shape, (*shape[:-1], 2048), shape,
                )
                draws = []
                for dimensions in dropout_shapes:
                    keep = F.dropout(torch.ones(dimensions, dtype=torch_dtype), p=0.1) != 0
                    self.assertTrue(keep.any().item(), "Маска dropout должна сохранить хотя бы одно значение")
                    self.assertFalse(keep.all().item(), "Маска dropout должна отключить хотя бы одно значение")
                    draws.append(keep.numpy())
                self.assertTrue(
                    torch.equal(torch.random.get_rng_state(), rng_after),
                    "Состояние генератора после воспроизведения масок должно совпасть с эталоном",
                )
            # При сравнении с вероятностью dropout NumPy трактует False и True как 0 и 1.
            shared_rng = Mock()
            shared_rng.random.side_effect = draws
            for dropout in (encoder.self_attn.dropout, encoder.dropout1, encoder.dropout, encoder.dropout2):
                dropout.rng = shared_rng
        else:
            torch_y = reference(torch_x, **torch_kwargs)

        torch_y.backward(torch.from_numpy(grad))
        assert_matches(encoder.forward(x, **kwargs), torch_y, "Выход энкодера")
        assert_matches(encoder.backward(grad), torch_x.grad, "Градиент по входу энкодера")
        parameter_grads = encoder.gradients()
        self.assertEqual(
            set(parameter_grads),
            set(dict(reference.named_parameters())),
            "Набор имён параметров с градиентами должен совпадать с PyTorch",
        )
        for name, parameter in reference.named_parameters():
            assert_matches(parameter_grads[name], parameter.grad, f"Градиент параметра {name}")

    def test_05_eval_without_masks(self):
        """Проверяет режим eval без масок в float32 и float64."""
        for dtype in (np.float64, np.float32):
            with self.subTest(dtype=dtype):
                self.compare_encoder((5, 2, 12), dtype=dtype)

    def test_06_unbatched_causal_and_padding_masks(self):
        """Проверяет причинную маску и маску заполнителей на одной последовательности."""
        causal = np.triu(np.ones((5, 5), dtype=bool), k=1)
        self.compare_encoder((5, 12), src_mask=causal, is_causal=True)
        padding = np.array([False, False, False, True, True])
        self.compare_encoder((5, 12), src_mask=causal, src_key_padding_mask=padding)

    def test_07_additive_masks_including_fully_masked_row(self):
        """Проверяет числовые маски и строку с полностью отключённым вниманием."""
        mask = self.rng.normal(size=(2 * 3, 5, 5)) * 0.1
        mask[:, 0, :] = -np.inf
        padding = np.array([[0, 0, 0, -np.inf, -np.inf], [0, 0, 0, 0, -np.inf]])
        self.compare_encoder((5, 2, 12), nontrivial_affine=True, src_mask=mask, src_key_padding_mask=padding)

    def test_08_train_with_default_dropout(self):
        """Проверяет режим train с одинаковыми масками dropout в NumPy и PyTorch."""
        self.compare_encoder((7, 3, 12), training=True)


if __name__ == "__main__":
    unittest.main()
