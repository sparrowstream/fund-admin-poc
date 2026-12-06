"""Split a capital call into whole cents.

The call maker and the test-data script both use this, so a notice and the
bank file bill the same amount. Leftover cents follow the order of the
investor list. Pass that list in investor-id order.
"""

from __future__ import annotations


def allocate_call(
    investors: list[dict[str, object]], percent: int
) -> tuple[int, list[int]]:
    """Return the call total and one amount per investor.

    The total is the combined commitment times the percent, in whole cents.
    Each investor starts with their own commitment times that percent. Any
    cents left over are handed out one at a time from the start of the list.
    """
    total_commitment = sum(int(investor["commitment_cents"]) for investor in investors)
    call_total = total_commitment * percent // 100
    amounts = [
        int(investor["commitment_cents"]) * percent // 100 for investor in investors
    ]
    leftover = call_total - sum(amounts)
    count = len(amounts)
    index = 0
    while leftover > 0 and count > 0:
        amounts[index % count] += 1
        leftover -= 1
        index += 1
    return call_total, amounts
