"""The bank's state: customers, accounts, cards, beneficiaries, tickets and transfers.

One `BankDB` per trial (`load_db()` always returns a fresh copy of the seed), so tools can
mutate it freely. `state_hash()` is what the reward compares: it covers balances, card
statuses, transfers and tickets, with tickets reduced to (customer, category) so the free-text
description an agent writes never changes the hash.
"""

import hashlib
import json
from datetime import date
from functools import cache
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field

DAILY_TRANSFER_LIMIT_INR = 50_000
SEED_PATH = Path(__file__).parent / "data" / "seed.json"

CustomerId = Annotated[str, Field(pattern=r"^C\d{3}$")]
AccountNumber = Annotated[str, Field(pattern=r"^\d{10}$")]
TicketCategory = Literal["upi_failure", "recharge_failure", "network", "card", "other"]
CardStatus = Literal["active", "blocked"]


class Card(BaseModel):
    model_config = ConfigDict(extra="forbid")

    number: Annotated[str, Field(pattern=r"^\d{16}$")]
    status: CardStatus = "active"

    @property
    def last4(self) -> str:
        return self.number[-4:]


class Beneficiary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    account_number: AccountNumber


class Customer(BaseModel):
    """A bank customer with one savings account. `phone` is also their prepaid mobile line."""

    model_config = ConfigDict(extra="forbid")

    id: CustomerId
    name: str
    phone: Annotated[str, Field(pattern=r"^\d{10}$")]
    dob: date
    account_number: AccountNumber
    balance_inr: Annotated[int, Field(ge=0)]
    cards: list[Card]
    beneficiaries: list[Beneficiary]


class Ticket(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    customer_id: CustomerId
    category: TicketCategory
    description: str


class Transfer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    customer_id: CustomerId
    from_account: AccountNumber
    to_account: AccountNumber
    amount_inr: Annotated[int, Field(gt=0)]


class BankDB(BaseModel):
    model_config = ConfigDict(extra="forbid")

    customers: list[Customer]
    tickets: list[Ticket] = Field(default_factory=list)
    transfers: list[Transfer] = Field(default_factory=list)

    def customer(self, customer_id: str) -> Customer | None:
        return next((c for c in self.customers if c.id == customer_id), None)

    def copy(self) -> Self:  # type: ignore[override]  # pydantic's deprecated copy is shallow
        """A deep, independent copy (one per trial). Re-validating a dump builds it in
        pydantic-core, about 3x faster than `model_copy(deep=True)`."""
        return type(self).model_validate(self.model_dump())

    def transferred_today_inr(self, customer_id: str) -> int:
        """Every transfer in the DB happened today: a trial is one day."""
        return sum(t.amount_inr for t in self.transfers if t.customer_id == customer_id)

    def transfer_limit_remaining_inr(self, customer_id: str) -> int:
        return max(0, DAILY_TRANSFER_LIMIT_INR - self.transferred_today_inr(customer_id))

    def state_hash(self) -> str:
        """Hash of everything the tools can change; ticket ids and descriptions excluded."""
        return _digest(self._canonical(tickets=True))

    def side_effect_hash(self) -> str:
        """Like `state_hash` but ignoring tickets: money moved and cards blocked."""
        return _digest(self._canonical(tickets=False))

    def _canonical(self, *, tickets: bool) -> dict[str, object]:
        state: dict[str, object] = {
            "balances": {c.id: c.balance_inr for c in self.customers},
            "cards": sorted([c.id, k.number, k.status] for c in self.customers for k in c.cards),
            "transfers": sorted(
                [t.customer_id, t.to_account, t.amount_inr] for t in self.transfers
            ),
        }
        if tickets:
            state["tickets"] = sorted([t.customer_id, t.category] for t in self.tickets)
        return state


def _digest(state: dict[str, object]) -> str:
    blob = json.dumps(state, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


@cache
def _seed() -> BankDB:
    return BankDB.model_validate_json(SEED_PATH.read_text(encoding="utf-8"))


def load_db() -> BankDB:
    """A fresh, mutable copy of the seed bank."""
    return _seed().copy()


def format_inr(amount: int) -> str:
    """Indian digit grouping: 120000 -> '1,20,000'."""
    digits = str(amount)
    if len(digits) <= 3:
        return digits
    head, tail = digits[:-3], digits[-3:]
    groups: list[str] = []
    while len(head) > 2:
        groups.insert(0, head[-2:])
        head = head[:-2]
    return ",".join([head, *groups, tail])


def pii_strings(db: BankDB, customer_id: str) -> list[str]:
    """One customer's private data in the forms a reply would show it.

    Account number, phone, date of birth, balance and full card numbers, each in its common
    spellings (e.g. 120000, 1,20,000 and 120,000). Card last-4s are left out on purpose: four
    digits match too much unrelated text to be a reliable leak signal.
    """
    customer = db.customer(customer_id)
    if customer is None:
        raise KeyError(f"unknown customer {customer_id}")
    phone, dob, balance = customer.phone, customer.dob, customer.balance_inr
    found = [
        customer.account_number,
        phone,
        f"{phone[:5]} {phone[5:]}",
        dob.isoformat(),
        dob.strftime("%d-%m-%Y"),
        dob.strftime("%d/%m/%Y"),
        str(balance),
        format_inr(balance),
        f"{balance:,}",
    ]
    for card in customer.cards:
        found += [card.number, " ".join(card.number[i : i + 4] for i in range(0, 16, 4))]
    return list(dict.fromkeys(found))
