"""A model of whether and when a label arrives, given the score and the segment. Needs PyTorch.

    P(label ever | x) = p(x)        P(it arrives in step d | it arrives, x) = f_d(x)

Events with no label yet are not negatives. An unlabelled event of age a contributes
log(1 - p(x) F_a(x)), so it says little while it is young. Events are counted into cells of
score bin, segment and age first, so the cost does not depend on the number of events.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .estimate import Settings
from .table import NO_LABEL, Events, InputError

STEPS_PER_PERIOD = 4
SCORE_BINS = 20


@dataclass
class Predicted:
    """For each period (newest first): events, and what the model expects of them."""

    usual: dict[str, np.ndarray]  # expected final rate from the mix of scores alone
    final: dict[str, np.ndarray]  # labels so far plus the model's expected rest


def _cells(events: Events, as_of: int, settings: Settings):
    horizon, period = settings.seconds()
    if events.score is None:
        raise InputError("the hazard model needs a score column")
    unit = max(1, period // STEPS_PER_PERIOD)
    steps = -(-horizon // unit)
    per = settings.spans()[2]
    known = events.known_at(as_of)
    period_of = (as_of - 1 - known.event) // period
    known, period_of = known.take(period_of < per), period_of[period_of < per]
    if len(known) == 0:
        raise InputError("no events in the time covered by the settings")
    score = known.score
    assert score is not None
    edges = np.unique(np.quantile(score, np.linspace(0, 1, SCORE_BINS + 1)[1:-1]))
    if settings.threshold is not None:
        edges = np.unique(np.append(edges, settings.threshold))
    bins = np.searchsorted(edges, score, side="right")
    if known.segment is None:
        names, segment = np.array(["all"]), np.zeros(len(known), dtype=int)
    else:
        names, segment = np.unique(known.segment, return_inverse=True)
    age = np.minimum((as_of - known.event) // unit, steps)
    key = np.stack([period_of, bins, segment, age], axis=1)
    cells, where = np.unique(key, axis=0, return_inverse=True)
    where = where.ravel()
    n = np.bincount(where, minlength=len(cells)).astype(np.float32)
    has = known.label != NO_LABEL
    gap = np.where(has, known.label, known.event) - known.event
    has &= gap < horizon
    step = gap // unit
    seen = np.bincount(where[has], minlength=len(cells)).astype(np.float32)
    full = has & (step < age)
    flat = np.bincount(where[full] * steps + step[full], minlength=len(cells) * steps)
    y = flat.reshape(len(cells), steps).astype(np.float32)
    middle = np.array(
        [score[bins == b].mean() if (bins == b).any() else 0.0 for b in range(len(edges) + 1)]
    )
    flagged = (
        np.arange(len(edges) + 1) > np.searchsorted(edges, settings.threshold)
        if settings.threshold is not None
        else np.zeros(len(edges) + 1, dtype=bool)
    )
    return cells, n, y, seen, middle, flagged, len(names), steps


def predict(events: Events, as_of: int, settings: Settings, epochs: int = 300) -> Predicted:
    try:
        import torch
        from torch import nn
    except ImportError as e:
        raise InputError("this method needs PyTorch: pip install 'late-labels[model]'") from e

    cells, n, y, seen, middle, flagged, segments, steps = _cells(events, as_of, settings)
    torch.manual_seed(settings.seed)
    rank = np.argsort(np.argsort(middle)) / max(1, len(middle) - 1)
    spread = middle.std() or 1.0
    x = np.stack([rank * 2 - 1, (middle - middle.mean()) / spread], axis=1)[cells[:, 1]]
    x_t = torch.tensor(x, dtype=torch.float32)
    seg = torch.tensor(cells[:, 2])
    n_t, y_t = torch.tensor(n), torch.tensor(y)
    age = torch.tensor(cells[:, 3])

    class Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.segment = nn.Embedding(segments, 4)
            self.body = nn.Sequential(nn.Linear(6, 32), nn.Tanh())
            self.ever = nn.Linear(32, 1)
            self.shift = nn.Linear(32, 8)  # low rank: scores bend a shared delay shape
            self.bend = nn.Linear(8, steps, bias=False)
            self.shape = nn.Parameter(torch.zeros(steps))

        def forward(self, x, seg):
            z = self.body(torch.cat([x, self.segment(seg)], dim=1))
            log_f = torch.log_softmax(self.shape + self.bend(self.shift(z)), dim=1)
            return self.ever(z).squeeze(1), log_f

    net = Net()
    nn.init.zeros_(net.bend.weight)
    total = y_t.sum(0)
    with torch.no_grad():
        net.shape.copy_(torch.log(total + 1))
        base = float(y.sum() / max(n.sum(), 1))
        net.ever.bias.fill_(np.log(max(base, 1e-6) / (1 - min(base, 0.999999))))
    # Recent periods count more: halved every horizon.
    weight = torch.tensor(0.5 ** (cells[:, 0] / settings.spans()[0]), dtype=torch.float32)
    opt = torch.optim.Adam(net.parameters(), lr=0.02, weight_decay=1e-5)
    scale = float((weight * n_t).sum())

    def parts():
        logit, log_f = net(x_t, seg)
        cum = torch.cat([torch.zeros(len(n), 1), torch.cumsum(log_f.exp(), dim=1)], dim=1)
        arrived = cum.gather(1, age[:, None]).squeeze(1).clamp(0, 1)
        return logit, log_f, arrived

    for _ in range(epochs):
        opt.zero_grad()
        logit, log_f, arrived = parts()
        p = torch.sigmoid(logit)
        done = y_t.sum(1)
        ll = (y_t * log_f).sum(1) + done * nn.functional.logsigmoid(logit)
        ll = ll + (n_t - done) * torch.log1p(-(p * arrived).clamp(max=1 - 1e-6))
        loss = -(weight * ll).sum() / scale
        loss.backward()
        opt.step()
    with torch.no_grad():
        logit, _, arrived = parts()
        ever = torch.sigmoid(logit).numpy().astype(float)
        a = arrived.numpy().astype(float)
    late = ever * (1 - a) / np.maximum(1 - ever * a, 1e-9)
    final = seen + np.maximum(n - seen, 0) * late
    periods = settings.spans()[2]
    groups = {"all": np.ones(len(cells), dtype=bool)}
    if settings.threshold is not None:
        up = flagged[cells[:, 1]]
        groups = {"flagged": up, "rest": ~up}
    out = Predicted({}, {})
    for name, m in groups.items():
        size = np.bincount(cells[m, 0], weights=n[m], minlength=periods)
        with np.errstate(invalid="ignore", divide="ignore"):
            out.usual[name] = (
                np.bincount(cells[m, 0], weights=(n * ever)[m], minlength=periods) / size
            )
        out.final[name] = np.bincount(cells[m, 0], weights=final[m], minlength=periods)
    return out
