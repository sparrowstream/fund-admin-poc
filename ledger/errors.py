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
