import gzip
import hashlib
from pathlib import Path
import struct
from urllib.request import urlopen

import numpy as np

from numpy_mlp import MLP, MSELoss


# Настройки обучения
EPOCHS = 15
BATCH_SIZE = 128
LEARNING_RATE = 0.2
SEED = 42
DATA_DIR = Path("data/mnist")

MNIST_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
MNIST_MD5 = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}


def mnist_file(data_dir, name):
    path = data_dir / name
    compressed = path.read_bytes() if path.is_file() else None
    expected = MNIST_MD5[name]
    if compressed is None or hashlib.md5(compressed, usedforsecurity=False).hexdigest() != expected:
        with urlopen(MNIST_URL + name, timeout=30) as response:
            compressed = response.read()
        if hashlib.md5(compressed, usedforsecurity=False).hexdigest() != expected:
            raise ValueError(f"MNIST checksum mismatch: {name}")
        temporary = path.with_suffix(".tmp")
        temporary.write_bytes(compressed)
        temporary.replace(path)
    return gzip.decompress(compressed)


def load_split(data_dir, split):
    images = mnist_file(data_dir, f"{split}-images-idx3-ubyte.gz")
    labels = mnist_file(data_dir, f"{split}-labels-idx1-ubyte.gz")
    image_magic, count, height, width = struct.unpack_from(">4I", images)
    label_magic, label_count = struct.unpack_from(">2I", labels)
    if (image_magic, label_magic, height, width, label_count) != (2051, 2049, 28, 28, count):
        raise ValueError(f"Invalid MNIST IDX headers: {split}")
    x = np.frombuffer(images, dtype=np.uint8, offset=16).reshape(count, height * width)
    y = np.frombuffer(labels, dtype=np.uint8, offset=8)
    return x.astype(np.float32) / 255.0, y


def evaluate(model, images, labels, batch_size):
    correct = 0
    squared_error = 0.0
    targets = np.eye(10, dtype=np.float32)
    for start in range(0, len(images), batch_size):
        batch = slice(start, start + batch_size)
        scores = model.forward(images[batch])
        correct += np.count_nonzero(scores.argmax(axis=1) == labels[batch])
        squared_error += np.sum((scores - targets[labels[batch]]) ** 2, dtype=np.float64)
    return squared_error / (len(labels) * 10), correct / len(labels)


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_x, train_y = load_split(DATA_DIR, "train")
    test_x, test_y = load_split(DATA_DIR, "t10k")
    print(f"MNIST: {len(train_x):,} training images, {len(test_x):,} test images", flush=True)

    model = MLP(seed=SEED)
    loss = MSELoss()
    targets = np.eye(10, dtype=np.float32)[train_y]
    rng = np.random.default_rng(SEED)
    for epoch in range(1, EPOCHS + 1):
        squared_error = 0.0
        order = rng.permutation(len(train_x))
        for start in range(0, len(order), BATCH_SIZE):
            batch = order[start:start + BATCH_SIZE]
            scores = model.forward(train_x[batch])
            squared_error += loss.forward(scores, targets[batch]).item() * len(batch)
            model.backward(loss.backward())
            model.step(LEARNING_RATE)
        print(f"Epoch {epoch:02d} | train MSE {squared_error / len(train_x):.5f}", flush=True)

    test_mse, test_accuracy = evaluate(model, test_x, test_y, BATCH_SIZE)
    print(f"Test MSE {test_mse:.5f} | accuracy {test_accuracy:.2%}", flush=True)


if __name__ == "__main__":
    main()
