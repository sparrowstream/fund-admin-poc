"""Errors raised when the ledger refuses a write."""


class LedgerError(Exception):
    """The ledger refused a write."""


class UnbalancedEntry(LedgerError):
    """Debits and credits are not equal, so the entry was not posted."""

    def __init__(self, debits: int, credits: int) -> None:
        self.debits = debits
        self.credits = credits
        super().__init__(
            f"Entry rejected because debits ({debits}) do not equal credits ({credits})."
        )


class UnknownEntry(LedgerError):
    """There is no journal entry with this id, so it cannot be reversed."""

    def __init__(self, entry_id: int) -> None:
        self.entry_id = entry_id
        super().__init__(f"No journal entry with id {entry_id}.")


class UnknownEntity(LedgerError):
    """There is no entity with this id."""

    def __init__(self, entity_id: int) -> None:
        self.entity_id = entity_id
        super().__init__(f"No entity with id {entity_id}.")


class UnknownAccount(LedgerError):
    """There is no account with this id."""

    def __init__(self, account_id: int) -> None:
        self.account_id = account_id
        super().__init__(f"No account with id {account_id}.")


class ForeignEntityLine(LedgerError):
    """A line's account belongs to a different entity than the entry."""

    def __init__(self, account_id: int, account_entity_id: int, entry_entity_id: int) -> None:
        self.account_id = account_id
        self.account_entity_id = account_entity_id
        self.entry_entity_id = entry_entity_id
        super().__init__(
            f"Entry rejected because account {account_id} belongs to entity "
            f"{account_entity_id}, while the entry belongs to entity {entry_entity_id}."
        )


class MixedCurrency(LedgerError):
    """One entry uses accounts in more than one currency."""

    def __init__(self, currencies: set[str] | frozenset[str]) -> None:
        self.currencies = frozenset(currencies)
        listed = ", ".join(sorted(self.currencies))
        super().__init__(
            f"Entry rejected because its lines use more than one currency ({listed})."
        )


class LinkedEntryMismatch(LedgerError):
    """The two inter-entity entries do not match, so neither was posted."""
