"""Settings and provided datasets for MP4."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MAX_ITER: int = 6

DOCS = {
    "vpn": "VPN: install the client from the portal and sign in with SSO.",
    "leave": "Leave: employees get 20 vacation days per year.",
    "expense": "Expenses over $50 need a receipt; reimbursed within two weeks.",
}

FACTS = {
    "vacation_days": 20,
    "hr_headcount": 12,
    "it_headcount": 8,
}
