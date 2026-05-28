import statistics
import time

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def prepare_data() -> TensorDataset:
    features = torch.randn(10000, 128)
    labels = torch.randint(0, 2, (10000,))
    return TensorDataset(features, labels)


def build_model() -> nn.Module:
    return nn.Sequential(
        nn.Linear(128, 512),
        nn.ReLU(),
        nn.Linear(512, 128),
        nn.ReLU(),
        nn.Linear(128, 2),
    )


def make_loader(device: torch.device) -> DataLoader:
    cuda_input_pipeline = device.type == "cuda"
    return DataLoader(
        prepare_data(),
        batch_size=256,
        shuffle=True,
        pin_memory=cuda_input_pipeline,
        num_workers=2 if cuda_input_pipeline else 0,
        persistent_workers=cuda_input_pipeline,
    )


def cuda_event_pair() -> tuple[torch.cuda.Event, torch.cuda.Event]:
    return torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)


def move_batch(data: torch.Tensor, target: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    data = data.to(device, non_blocking=True)
    target = target.to(device, non_blocking=True)
    # Noise is allocated on the same device as the batch, so there is no extra CPU->GPU copy.
    return data + torch.randn_like(data), target


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model().to(device).train()
    dataloader = make_loader(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    forward_times: list[float] = []
    backward_times: list[float] = []
    logged_losses: list[float] = []
    use_cuda_timing = device.type == "cuda"

    for batch_idx, batch in enumerate(dataloader):
        data, target = move_batch(*batch, device)
        optimizer.zero_grad(set_to_none=True)

        if use_cuda_timing:
            f_start, f_end = cuda_event_pair()
            b_start, b_end = cuda_event_pair()
            f_start.record()
        else:
            f_start = time.perf_counter()

        logits = model(data)
        loss = criterion(logits, target)

        if use_cuda_timing:
            f_end.record()
            b_start.record()
        else:
            forward_times.append(time.perf_counter() - f_start)
            b_start = time.perf_counter()

        loss.backward()

        if use_cuda_timing:
            b_end.record()
        else:
            backward_times.append(time.perf_counter() - b_start)

        optimizer.step()

        if use_cuda_timing:
            torch.cuda.synchronize()
            forward_times.append(f_start.elapsed_time(f_end) / 1000)
            backward_times.append(b_start.elapsed_time(b_end) / 1000)

        if batch_idx % 20 == 0:
            loss_value = loss.detach().item()
            logged_losses.append(loss_value)
            print(f"Batch {batch_idx} loss: {loss_value:.4f}")

    print(
        f"Epoch finished, avg forward time is {statistics.mean(forward_times)}, "
        f"avg backward time is {statistics.mean(backward_times)}"
    )


if __name__ == "__main__":
    train()
