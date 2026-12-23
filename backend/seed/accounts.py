"""The seed's demo accounts. Public demo values: the sign-in page and the README list them.

Customers 1 to 4 own the hand-placed scenario orders (see scenarios.py), so they are the
ones worth signing in as; they share one password. Every other seed customer has none and
cannot sign in. One staff account answers tickets in the human console.
"""

DEMO_CUSTOMER_IDS: tuple[int, ...] = (1, 2, 3, 4)
DEMO_CUSTOMER_PASSWORD = "demo-customer-pass"  # gitleaks:allow

DEMO_STAFF_ID = 1
DEMO_STAFF_NAME = "Store staff"
DEMO_STAFF_EMAIL = "staff@example.com"
DEMO_STAFF_PASSWORD = "demo-staff-pass"  # gitleaks:allow
# A fixed age, not a random draw: drawing would shift every random order after it.
DEMO_STAFF_AGE_DAYS = 400
