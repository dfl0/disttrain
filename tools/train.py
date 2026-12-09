"""Train and evaluate a single-process CPU baseline."""
import argparse
import json
import socket
from time import perf_counter

import torch

from disttrain.data import build_train_loader, limit_dataset, load_datasets
from disttrain.models import BasicBlock, LeNet, ResNet20CIFAR, disable_state, init_params
from disttrain.topology import load_topology


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", help="distributed run config to take workload settings from")
    parser.add_argument("--data-root", required=True, help="prepared local dataset directory")
    args = parser.parse_args()
    config = load_topology(args.config)
    training = config["training"]
    if training["local_steps"] != 1 or training["max_rounds"] is not None:
        parser.error("the baseline uses full epochs and one SGD step per batch")

    seed = training["seed"]
    threads = training["cpu_threads"]
    if threads is not None:
        torch.set_num_threads(threads)
        torch.set_num_interop_threads(threads)
    torch.manual_seed(seed)
    mnist = config["workload"] == "lenet_mnist"
    model = LeNet() if mnist else ResNet20CIFAR(BasicBlock, layers=[3, 3, 3], num_classes=10)
    model.apply(disable_state)
    model.apply(init_params)
    optimizer = torch.optim.SGD(model.parameters(), lr=training["learning_rate"])
    loss_fn = torch.nn.CrossEntropyLoss()

    train, test = load_datasets(args.data_root, name="mnist" if mnist else "cifar10")
    train = limit_dataset(train, config["data"]["train_samples"], seed)
    test = limit_dataset(test, config["data"]["eval_samples"], seed)
    batch_size = training["batch_size"]
    workers = training["num_workers"]
    loader = build_train_loader(train, 1, 0, batch_size, seed, workers)
    test_loader = torch.utils.data.DataLoader(test, batch_size=batch_size, num_workers=workers)

    model.train()
    samples = updates = 0
    start = perf_counter()
    for epoch in range(training["n_epochs"]):
        loader.sampler.set_epoch(epoch)
        for inputs, targets in loader:
            optimizer.zero_grad(set_to_none=True)
            loss_fn(model(inputs), targets).backward()
            optimizer.step()
            samples += len(targets)
            updates += 1
    training_s = perf_counter() - start

    start = perf_counter()
    model.eval()
    correct = eval_samples = 0
    total_loss = 0.0
    with torch.no_grad():
        for inputs, targets in test_loader:
            logits = model(inputs)
            total_loss += loss_fn(logits, targets).item() * len(targets)
            correct += (logits.argmax(1) == targets).sum().item()
            eval_samples += len(targets)
    print(json.dumps(dict(host=socket.gethostname(), workload=config["workload"], seed=seed,
                          batch_size=batch_size, learning_rate=training["learning_rate"],
                          epochs=training["n_epochs"], cpu_threads=torch.get_num_threads(),
                          num_workers=workers, samples=samples, updates=updates,
                          training_s=training_s, samples_per_s=samples / training_s,
                          eval_s=perf_counter() - start, eval_samples=eval_samples,
                          accuracy_pct=100 * correct / eval_samples, loss=total_loss / eval_samples),
                     indent=2))


if __name__ == "__main__":
    main()
