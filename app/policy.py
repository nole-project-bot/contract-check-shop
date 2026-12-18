"""Halden Trail refund policy, as data.

The numbers in the refund policy (windows, fees, limits) live here and NOT
inside the decision code. A policy change (like the holiday change) is then a
new Policy object, not an edit to the rules.

Money is always Decimal, never float: 0.1 + 0.2 != 0.3 in float, and refund
amounts have to be exact to the cent.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import ROUND_HALF_UP, Decimal

CENT = Decimal("0.01")


def money(x) -> Decimal:
    """Turn a number into Decimal rounded half-up to cents (51.425 -> 51.43)."""
    return Decimal(str(x)).quantize(CENT, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class Policy:
    version: str
    window_days: int = 30            # R1: full refund window
    late_window_days: int = 60       # R2: store credit / exchange window
    defect_days: int = 365           # R3: defect cover
    label_fee: Decimal = Decimal("8.00")          # R5
    approval_limit: Decimal = Decimal("250.00")   # R10 (strictly above needs approval)
    incomplete_deduction: Decimal = Decimal("0.15")  # R7
    # Holiday change: (month, day) start and end, inclusive, of the delivery date.
    holiday_window: tuple[tuple[int, int], tuple[int, int]] | None = None
    holiday_window_days: int | None = None
    late_credit_bonus: Decimal = Decimal("0")     # +10% on late store credit in V2
    max_returns_90d: int = 3                      # R11: more than this -> person

    def refund_window_for(self, delivered_on: date) -> int:
        """Days in the full-refund window for an order delivered on this date."""
        if self.holiday_window and self.holiday_window_days is not None:
            (sm, sd), (em, ed) = self.holiday_window
            start = date(delivered_on.year, sm, sd)
            end = date(delivered_on.year, em, ed)
            if start <= delivered_on <= end:
                return self.holiday_window_days
        return self.window_days


POLICY_V1 = Policy(version="v1")

# Holiday change: delivered Nov 15 to Dec 31 -> 45-day full-refund window;
# late store credit gets +10% after the label fee; approval limit drops to 150.
POLICY_V2 = Policy(
    version="v2-holiday",
    holiday_window=((11, 15), (12, 31)),
    holiday_window_days=45,
    late_credit_bonus=Decimal("0.10"),
    approval_limit=Decimal("150.00"),
)
