"""Advisory indicator for candidate stimulation windows (live).

This only *advises*: it never delivers a stimulus. Delivery lives behind a separate
StimulationController, and delivered events are recorded only when hardware reports them.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .blinks import BlinkStatus, EyeState


@dataclass(frozen=True)
class AdvisorySettings:
    min_time_since_reopen_s: float = 0.5
    min_stable_s: float = 0.3  # no fast-movement candidate for this long
    min_pupil_confidence: float = 0.8
    enabled: bool = True


@dataclass
class AdvisoryState:
    candidate: bool
    reasons: list[str] = field(default_factory=list)


class StimulationAdvisor:
    def __init__(self, settings: AdvisorySettings | None = None):
        self.s = settings or AdvisorySettings()
        self._last_fast_t: float | None = None
        self._first_t: float | None = None

    def update(self, t: float, blink: BlinkStatus, pupil_confidence: float, fast_movement: bool) -> AdvisoryState:
        if self._first_t is None:
            self._first_t = t
        if fast_movement:
            self._last_fast_t = t
        reasons = []
        if not self.s.enabled:
            return AdvisoryState(False, ["disabled"])
        if blink.state != EyeState.OPEN:
            reasons.append(f"eye {blink.state.value}")
        elif blink.time_since_reopen_s is not None and blink.time_since_reopen_s < self.s.min_time_since_reopen_s:
            reasons.append("too soon after reopening")
        if pupil_confidence < self.s.min_pupil_confidence:
            reasons.append("low pupil confidence")
        stable_since = self._last_fast_t if self._last_fast_t is not None else self._first_t
        if t - stable_since < self.s.min_stable_s:
            reasons.append("recent fast movement" if self._last_fast_t is not None else "warming up")
        return AdvisoryState(not reasons, reasons)
