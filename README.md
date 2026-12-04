# Лабораторная работа 2. Обратное распространение ошибки

В первой части MLP учится распознавать цифры MNIST. На 10 000 тестовых изображений модель правильно распознала **9 583 цифры из 10 000 (95,83%)**. Во второй части реализован один `TransformerEncoderLayer`. Его выход, градиент по входу и градиенты всех 12 тензоров параметров совпали с PyTorch в пределах численной погрешности.

## Запуск

```sh
# Зависимости
python -m pip install numpy torch

# Задание 1
python train_mnist.py

# Задание 2
python -m unittest -v
```

Настройки обучения находятся в начале `train_mnist.py`. Меняйте `EPOCHS` для числа эпох, `BATCH_SIZE` для размера батча и `LEARNING_RATE` для скорости обучения. При первом запуске скрипт загружает MNIST в каталог `DATA_DIR` (по умолчанию `data/mnist`). Результаты получены с NumPy 2.4.1 и PyTorch 2.10.0+cpu.



## Файлы

- [`numpy_mlp.py`](numpy_mlp.py) — MLP, MSE и формулы производных в докстрингах.
- [`train_mnist.py`](train_mnist.py) — загрузка MNIST, обучение и оценка точности.
- [`numpy_transformer.py`](numpy_transformer.py) — энкодер с ручным `forward` и `backward`.
- [`test_against_torch.py`](test_against_torch.py) — 8 тестов для сравнения с PyTorch, включая один шаг SGD и режимы `train` и `eval` энкодера.
