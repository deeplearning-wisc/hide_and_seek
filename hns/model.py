import torch
from torch import nn
from torch.nn import functional as F

from .data import collate


class Detector(nn.Module):
    def __init__(self, input_dim, hidden_dim=256, history=16):
        super().__init__()
        if min(input_dim, hidden_dim) < 1 or (history != "all" and (not isinstance(history, int) or history < 1)):
            raise ValueError("Model dimensions must be positive")
        self.history = history
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        if self.history == "all":
            states, _ = self.lstm(x)
            return self.fc(states).sigmoid().squeeze(-1)
        batch, steps, dim = x.shape
        padded = F.pad(x, (0, 0, self.history, 0))
        windows = torch.stack([padded[:, t:t + self.history] for t in range(steps)], dim=1)
        states, _ = self.lstm(windows.reshape(batch * steps, self.history, dim))
        return self.fc(states[:, -1].reshape(batch, steps, -1)).sigmoid().squeeze(-1)


def losses(scores, mask, success, inter_margin=1.0, intra_margin=0.2):
    peaks = torch.stack([values[valid][torch.topk(values[valid], k=1).indices].mean()
                         for values, valid in zip(scores, mask)])
    zero = scores.sum() * 0
    inter = zero
    if success.any() and (~success).any():
        inter = F.relu(inter_margin - peaks[~success, None] + peaks[success][None]).mean()
    terms = []
    for values, valid in zip(scores[~success], mask[~success]):
        values = values[valid]
        if len(values) < 2:
            continue
        onset = int((values[1:] - values[:-1]).detach().argmax()) + 1
        terms.append(F.relu(intra_margin - values[onset:].mean() + values[:onset].mean()))
    return inter, torch.stack(terms).mean() if terms else zero


@torch.inference_mode()
def predict(model, episodes, device, batch_size=64):
    model.eval()
    x, _, _ = collate(episodes, "cpu")
    scores = torch.cat([model(batch.to(device)).cpu() for batch in x.split(batch_size)])
    return [row[:len(features)].numpy() for row, (features, _) in zip(scores, episodes)]
