"""The same estimate for everything and for each segment."""

from __future__ import annotations

import numpy as np

from .backtest import calibrated
from .estimate import OWN_CURVE, Result, Settings, estimate
from .table import NO_LABEL, Events, InputError

EVERYTHING = "all events"


def by_segment(
    events: Events, as_of: int, settings: Settings, *, check: bool = True, limit: int = 20
) -> dict[str, Result]:
    """Largest segments first. Small ones borrow the delay curve of all events together."""
    whole = calibrated(events, as_of, settings) if check else estimate(events, as_of, settings)
    out = {EVERYTHING: whole}
    if events.segment is None:
        return out
    known = events.known_at(as_of)
    assert known.segment is not None
    names, sizes = np.unique(known.segment, return_counts=True)
    order = np.argsort(-sizes, kind="stable")
    horizon = settings.seconds()[0]
    for name in names[order][:limit]:
        part = known.take(known.segment == name)
        done = (part.event < as_of - horizon) & (part.label != NO_LABEL)
        try:
            if done.sum() >= OWN_CURVE:
                out[str(name)] = (calibrated if check else estimate)(part, as_of, settings)
            else:
                small = estimate(part, as_of, settings, curve_events=known)
                small.warnings.append(
                    "Too few labels for a delay curve of its own: it uses the curve of all "
                    "events, and its ranges were not checked against the past."
                )
                out[str(name)] = small
        except InputError as error:
            whole.warnings.append(f"Segment {name!s} left out: {error}.")
    if len(names) > limit:
        whole.warnings.append(f"Only the {limit} largest of {len(names)} segments are shown.")
    return out
