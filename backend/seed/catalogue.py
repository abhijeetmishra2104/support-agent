"""Fixed word lists for seed data. Tuples, never sets, so iteration order is stable."""

# Kept compact on purpose: one word per line would make these lists hard to scan.
# fmt: off
FIRST_NAMES: tuple[str, ...] = (
    "Ada", "Ben", "Chloe", "Dev", "Elena", "Farah", "George", "Hana", "Isaac", "Jun",
    "Kofi", "Lena", "Marco", "Nadia", "Omar", "Priya", "Quinn", "Rosa", "Sam", "Tara",
    "Uma", "Victor", "Wen", "Xavier", "Yara", "Zoe", "Aiden", "Bea", "Carlos", "Dana",
)

LAST_NAMES: tuple[str, ...] = (
    "Okafor", "Lovelace", "Nguyen", "Patel", "Garcia", "Kim", "Silva", "Mensah", "Cohen",
    "Rossi", "Haddad", "Tanaka", "Murphy", "Novak", "Larsen", "Ahmed", "Dubois", "Kowalski",
    "Reyes", "Schmidt", "Ito", "Brown", "Singh", "Moreau", "Walsh", "Costa", "Ali", "Berg",
)

STREETS: tuple[str, ...] = (
    "Maple Street", "Oak Avenue", "Pine Road", "Cedar Lane", "Elm Street", "Lakeview Drive",
    "Hillcrest Road", "River Road", "Sunset Boulevard", "Park Avenue", "Willow Way",
    "Birch Court", "Highland Avenue", "Church Street", "Mill Road", "Orchard Lane",
)
# fmt: on

# (city, region, first three digits of the ZIP code)
CITIES: tuple[tuple[str, str, str], ...] = (
    ("Springfield", "IL", "627"),
    ("Portland", "OR", "972"),
    ("Austin", "TX", "787"),
    ("Madison", "WI", "537"),
    ("Burlington", "VT", "054"),
    ("Boulder", "CO", "803"),
    ("Savannah", "GA", "314"),
    ("Tucson", "AZ", "857"),
    ("Richmond", "VA", "232"),
    ("Ann Arbor", "MI", "481"),
    ("Raleigh", "NC", "276"),
    ("Spokane", "WA", "992"),
)

# (sku, name, unit price in cents). Prices span $4 to $320 so orders land on both sides
# of the agent's $100 refund limit.
PRODUCTS: tuple[tuple[str, str, int], ...] = (
    ("MUG-001", "Ceramic mug", 1400),
    ("TEA-002", "Loose-leaf tea sampler", 2200),
    ("SOCK-003", "Wool socks", 1800),
    ("BOT-004", "Insulated water bottle", 3200),
    ("CAND-005", "Soy candle", 2600),
    ("NOTE-006", "Hardback notebook", 1200),
    ("PEN-007", "Fountain pen", 4500),
    ("LAMP-008", "Desk lamp", 6900),
    ("HEAD-009", "Wireless headphones", 24999),
    ("SPK-010", "Bluetooth speaker", 8900),
    ("BAG-011", "Canvas backpack", 7500),
    ("JKT-012", "Rain jacket", 12000),
    ("BOOT-013", "Hiking boots", 15900),
    ("KNF-014", "Chef's knife", 9800),
    ("PAN-015", "Cast-iron pan", 5400),
    ("BLK-016", "Throw blanket", 6200),
    ("PLT-017", "Potted succulent", 1600),
    ("PUZ-018", "1000-piece puzzle", 2400),
    ("YOGA-019", "Yoga mat", 3800),
    ("KBD-020", "Mechanical keyboard", 13900),
    ("MON-021", "27-inch monitor", 31999),
    ("CHR-022", "Office chair", 28500),
    ("CBL-023", "USB-C cable", 900),
    ("SOAP-024", "Handmade soap", 400),
    ("GRD-025", "Coffee grinder", 11500),
)

REFUND_REASONS: tuple[str, ...] = (
    "Item arrived damaged",
    "Item not as described",
    "Wrong size sent",
    "Parcel arrived late",
    "Missing part",
    "Changed mind after delivery",
)
