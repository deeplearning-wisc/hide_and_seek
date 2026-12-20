import torch
from torch import nn
from torch.nn import functional as F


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
        windows = padded.unfold(1, self.history, 1)[:, :steps].permute(0, 1, 3, 2)
        states, _ = self.lstm(windows.reshape(batch * steps, self.history, dim))
        return self.fc(states[:, -1]).sigmoid().reshape(batch, steps)


def losses(scores, mask, success, inter_margin=1.0, intra_margin=0.2):
    peaks = scores.masked_fill(~mask, -torch.inf).amax(1)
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
def predict(model, episodes, device):
    model.eval()
    return [model(x.to(device)[None])[0].cpu().numpy() for x, _ in episodes]
