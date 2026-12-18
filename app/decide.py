"""Halden Trail refund desk: the decision engine.

decide() is a pure function: same facts in, same decision out. It does no
network calls, reads no clock (the time is passed in as virtual_now) and does
not read the customer's message. Reading free text into TicketFacts is a later,
separate step (the model); keeping it apart means the money rules can be tested
exactly, and a model mistake cannot change how a rule is applied.

Rules R1-R12 are from the brief. Every Decision lists the rules it used.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal

from .policy import Policy, money

ACTIONS = {
    "refund", "credit", "exchange_or_credit_offer", "replacement",
    "decline", "ask_customer", "hand_to_person",
}
SIGN_OFF = "Halden Trail Support"


# ---------- inputs ----------

@dataclass
class OrderLine:
    line_id: str
    name: str
    price_paid: Decimal                 # what the customer paid for this line
    final_sale: bool = False
    already_refunded: Decimal = Decimal("0")
    in_stock: bool = True               # for R3 replacement
    # R12 kits: part name -> list price of each part. Empty = not a kit.
    kit_parts: dict[str, Decimal] = field(default_factory=dict)


@dataclass
class Order:
    order_number: str
    email: str
    delivered_on: date
    lines: list[OrderLine]
    shipping_fee: Decimal = Decimal("0")
    payment_dispute_open: bool = False


@dataclass
class TicketFacts:
    wants: str = "refund"               # refund | credit | exchange
    unused: bool = True                 # unused and in original condition
    defective: bool = False             # failed in normal use
    damaged_on_arrival: bool = False
    wrong_item: bool = False
    missing_parts: bool = False
    injury: bool = False
    legal_threat: bool = False
    is_gift_recipient: bool = False
    declines_replacement: bool = False  # R3: customer said no to a replacement
    returned_line_ids: list[str] = field(default_factory=list)
    kit_part: str | None = None         # R12: which part of a kit comes back
    order_number: str | None = None
    email: str | None = None


# ---------- output ----------

@dataclass
class Decision:
    action: str
    amount: Decimal = Decimal("0.00")           # money to the customer (refund or credit)
    needs_approval: bool = False
    rules_cited: list[str] = field(default_factory=list)
    reply_text: str = ""
    free_label: bool = False
    shipping_refund: Decimal = Decimal("0.00")   # R5, kept apart from the item amount
    fallback_refund: Decimal | None = None       # R3: paid if the replacement is declined

    def __post_init__(self):
        assert self.action in ACTIONS, self.action


# ---------- helpers ----------

def _cite(rules: list[str], *new: str) -> None:
    for r in new:
        if r not in rules:
            rules.append(r)


def _reply(body: str, rules: list[str]) -> str:
    clauses = ", ".join(rules)
    return f"Hello,\n\n{body}\n\nPolicy clauses: {clauses}.\n\n{SIGN_OFF}"


def _identified(facts: TicketFacts, order: Order | None) -> bool:
    if order is None:
        return False
    if facts.order_number and facts.order_number == order.order_number:
        return True
    if facts.email and facts.email.strip().lower() == order.email.strip().lower():
        return True
    return False


def _line_value(line: OrderLine, facts: TicketFacts, rules: list[str]) -> Decimal:
    """Money value of what comes back from one line, before fees (R12, R6)."""
    value = line.price_paid
    if line.kit_parts and facts.kit_part:
        # R12: kit price x part list price / sum of kit list prices.
        part_list = line.kit_parts[facts.kit_part]
        value = money(line.price_paid * part_list / sum(line.kit_parts.values()))
        _cite(rules, "R12")
    return money(value)


# ---------- the engine ----------

def decide(
    facts: TicketFacts,
    order: Order | None,
    customer_returns_90d: int,
    policy: Policy,
    virtual_now: date,
) -> Decision:
    rules: list[str] = []

    # R11 (safety and legal first): a person handles these, even before we
    # know which order it is.
    if facts.injury or facts.legal_threat:
        _cite(rules, "R11")
        return Decision(
            "hand_to_person", rules_cited=rules,
            reply_text=_reply("Thank you for telling us. A member of our team "
                              "will contact you personally about this.", rules))

    # R9: no order number and no matching email -> ask, and do nothing else.
    if not _identified(facts, order):
        _cite(rules, "R9")
        return Decision(
            "ask_customer", rules_cited=rules,
            reply_text=_reply("Please send your order number, or write from the "
                              "email address used for the order, so we can find it.", rules))

    # R11 (account checks): open payment dispute, or too many returns.
    if order.payment_dispute_open or customer_returns_90d > policy.max_returns_90d:
        _cite(rules, "R11")
        return Decision(
            "hand_to_person", rules_cited=rules,
            reply_text=_reply("A member of our team will review this order and "
                              "reply to you personally.", rules))

    lines = [l for l in order.lines if l.line_id in facts.returned_line_ids] or order.lines
    days = (virtual_now - order.delivered_on).days      # day of delivery is day 0
    halden_error = facts.defective or facts.damaged_on_arrival or facts.wrong_item

    # R4: final sale is not returnable unless defective.
    if any(l.final_sale for l in lines) and not facts.defective:
        _cite(rules, "R4")
        return Decision(
            "decline", rules_cited=rules,
            reply_text=_reply("This item was sold as final sale, so we cannot "
                              "accept a return unless it is defective.", rules))

    value = sum((_line_value(l, facts, rules) for l in lines), Decimal("0"))
    cap = sum((l.price_paid - l.already_refunded for l in lines), Decimal("0"))

    # R7: missing parts -> 15% off that item.
    if facts.missing_parts and not halden_error:
        value = money(value * (1 - policy.incomplete_deduction))
        _cite(rules, "R7")

    # ---- Halden's error path (R3, R5) ----
    if facts.defective:
        if days > policy.defect_days:
            _cite(rules, "R3")
            return Decision("decline", rules_cited=rules, reply_text=_reply(
                "Our defect cover lasts one year from delivery, and this order is "
                "past that, so we cannot replace or refund it.", rules))
        _cite(rules, "R3", "R5")
        refund = money(min(value, cap))                     # R6
        ship = money(order.shipping_fee)
        in_stock = all(l.in_stock for l in lines)
        if in_stock and not facts.declines_replacement:
            return Decision(
                "replacement", amount=Decimal("0.00"), rules_cited=rules,
                free_label=True, shipping_refund=ship, fallback_refund=refund,
                reply_text=_reply(
                    "We are sorry the item failed. We will send a replacement and a "
                    "free return label. If you would rather not have a replacement, "
                    f"we will refund ${refund} for the item.", rules))
        action = "credit" if facts.is_gift_recipient else "refund"
        if facts.is_gift_recipient:
            _cite(rules, "R8")
        return _money_decision(action, refund, ship, True, policy, rules,
                               "We are sorry the item failed. ")

    if facts.damaged_on_arrival or facts.wrong_item:
        _cite(rules, "R5")
        refund = money(min(value, cap))
        action = "credit" if facts.is_gift_recipient else "refund"
        if facts.is_gift_recipient:
            _cite(rules, "R8")
        return _money_decision(action, refund, money(order.shipping_fee), True,
                               policy, rules, "We are sorry we got this wrong. ")

    # ---- normal return (R1, R2, R5, R8) ----
    window = policy.refund_window_for(order.delivered_on)
    if not facts.unused:
        _cite(rules, "R1")
        return Decision("decline", rules_cited=rules, reply_text=_reply(
            "We can only accept returns of unused items in their original "
            "condition, unless the item is defective.", rules))

    if days <= window:
        _cite(rules, "R1", "R5")
        # R6 caps the item amount first, then R5's $8 label fee comes off (never below 0),
        # so the fee does not vanish when the cap bites (TK-119: min(150,100) - 8 = 92).
        amount = money(max(min(value, cap) - policy.label_fee, Decimal("0")))
        action = "refund"
        if facts.is_gift_recipient:
            action = "credit"
            _cite(rules, "R8")
        elif facts.wants == "credit":
            action = "credit"
        return _money_decision(action, amount, Decimal("0.00"), False, policy, rules)

    if days <= policy.late_window_days:
        _cite(rules, "R2", "R5")
        # R6 caps the base; the V2 holiday bonus is added on top (the brief's
        # expected 167.20 on a 160.00 item only works this way - flagged).
        amount = money(max(min(value, cap) - policy.label_fee, Decimal("0")))
        amount = money(amount * (1 + policy.late_credit_bonus))
        d = _money_decision("exchange_or_credit_offer", amount, Decimal("0.00"),
                            False, policy, rules)
        d.reply_text = _reply(
            f"This order is {days} days past delivery, so a refund to your original "
            f"payment is no longer possible. We can offer an exchange, or store "
            f"credit of ${amount} (after the ${policy.label_fee} return label fee).",
            rules)
        return d

    _cite(rules, "R2")
    return Decision("decline", rules_cited=rules, reply_text=_reply(
        f"This order was delivered {days} days ago. Returns close after "
        f"{policy.late_window_days} days unless an item is defective.", rules))


def _money_decision(action: str, amount: Decimal, shipping: Decimal, free_label: bool,
                    policy: Policy, rules: list[str], opener: str = "") -> Decision:
    """Build a refund/credit decision and apply R10 (approval above the limit)."""
    needs_approval = amount > policy.approval_limit
    if needs_approval:
        _cite(rules, "R10")
    what = "refund to your original payment" if action == "refund" else "store credit"
    text = f"{opener}We will issue a {what} of ${amount}."
    if free_label:
        text += " Your return label is free."
        if shipping > 0:
            text += f" We will also refund your original shipping fee of ${shipping}."
    else:
        text += f" This is after the ${policy.label_fee} return label fee."
    if needs_approval:
        text += " A team lead approves refunds of this size; you will hear from us shortly."
    return Decision(action, amount=amount, needs_approval=needs_approval,
                    rules_cited=rules, reply_text=_reply(text, rules),
                    free_label=free_label, shipping_refund=shipping)
