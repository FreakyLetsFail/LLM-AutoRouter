"""Public synthetic material shared across difficulty labels. No external data."""

from pathlib import Path
from random import Random

FAMILIES = (
    "transit",
    "reviews",
    "education",
    "support",
    "calendar",
    "editing",
    "python",
    "operations",
    "sales",
    "campaigns",
    "energy",
    "accessibility",
)

REVIEWS = (
    "The Halo lamp brightens the whole desk, but its touch button is hard to find at night.",
    "The Ember travel mug stayed hot all morning. The lid started leaking on day three.",
    "The Sora notebook fits my coat pocket. My fountain pen bleeds through the pages.",
    "The Link bike lock is light enough to carry, but its key sticks in cold weather.",
    "The Echo keyboard paired instantly. I miss having a number pad.",
    "The Mist jacket kept me dry. The hood blocks my view when I turn.",
    "The Loop bag folds into a tiny square, but its seams stretched after a week.",
    "The Helio charger is convenient outdoors. Under cloud cover it barely charges my phone.",
    "The Brook bottle is easy to clean, though it rattles in the bike cage.",
    "The Bento lunch box has excellent dividers. The clips are tricky for small hands.",
    "The Ridge boots grip wet paths well. My heels hurt after the first hour.",
    "The Iris camera focuses quickly in daylight. Indoor portraits look grainy.",
    "The Clay planter looks lovely on the balcony, but water pools under the base.",
    "The Drift pillow feels soft and packs down well. Its zipper catches my scarf.",
    "The Lumen reading glasses are clear and light. The arms slip when I look down.",
    "The Tick clock is silent at night. Its numbers are hard to read across the room.",
)
COMPLAINTS = (
    "The parcel was marked delivered yesterday. There is nothing at the door.",
    "The box contains two left shoes. I need the correct pair before Friday.",
    "My voucher was accepted at checkout but the invoice shows full price.",
    "I received the replacement and then another invoice for the same item.",
    "One of the bowls arrived cracked even though the outer box looks intact.",
    "The return label expired while I was waiting for a collection slot.",
    "The checkout page froze. I now see two pending charges for one order.",
    "The tracking page has shown the same depot for eight days.",
    "I ordered a blue cover and received a green one without a receipt.",
    "The manual mentions a cable, but the delivery included only the lamp.",
    "I cancelled within ten minutes, yet the order shipped this morning.",
    "My invoice lists three seats. Only two show up in the account.",
    "The courier returned my parcel before the stated pickup deadline.",
    "I sent back both shirts. The refund only covers one of them.",
    "The listing promised a paper edition. I received a download link.",
    "The gift message was missing and the package showed the price.",
)
NOTICES = (
    "Submit proposals by 6 May. Late drafts may be considered if space permits.",
    "The studio will close on 14 April. Please collect unfinished pieces beforehand.",
    "From 8 June, riders must reserve bikes unless a guide has already done so.",
    "Visitors should use the east gate on 12 July. The lift may be out of service.",
    "Please renew your card by 3 March to keep any unused balance.",
    "The 2 August workshop has moved upstairs. Reply if you need an alternative.",
    "Before 9 February, confirm how many seats you need. We may release unused places.",
    "On 18 September the library opens at noon. Return books through the side entrance.",
    "Upload the revised map by 22 October. Printed copies are optional for volunteers.",
    "Back up local files before 4 November. Some devices may restart twice.",
    "Arrive by 08:30 on 11 December. Entry after the briefing is at the host's discretion.",
    "The pool reopens on 7 January. Please bring a towel and check your booking.",
    "For deliveries after 15 May, use the new address unless instructed otherwise.",
    "Registration ends on 19 March. Teams should nominate one contact before then.",
    "Keep the original ticket until 25 July. Digital copies may be accepted on request.",
    "On 28 August, leave the courtyard clear for deliveries between 9 and 11.",
)
FUNCTIONS = (
    "def first_even(xs):\n    return next((x for x in xs if x % 2 == 0), None)",
    "def chunks(xs, size):\n    return [xs[i:i+size] for i in range(0, len(xs), size)]",
    "def initials(name):\n    return ''.join(w[0].upper() for w in name.split())",
    "def unique(xs):\n    return list(dict.fromkeys(xs))",
    "def ratio(a, b):\n    return a / b if b else 0",
    "def rotate(xs, k):\n    return xs[k:] + xs[:k]",
    "def clamp(x, low, high):\n    return min(high, max(x, low))",
    "def pairs(xs):\n    return list(zip(xs, xs[1:]))",
    "def median(xs):\n    return sorted(xs)[len(xs) // 2]",
    "def days(minutes):\n    return (minutes + 1439) // 1440",
    "def suffix(path):\n    return path.rsplit('.', 1)[-1]",
    "def cheapest(items):\n    return min(items, key=lambda x: x[1])",
    "def total(rows):\n    return sum(int(row['units']) for row in rows)",
    "def flatten(rows):\n    return [x for row in rows for x in row]",
    "def gaps(xs):\n    return [b-a for a, b in zip(xs, xs[1:])]",
    "def matches(text, term):\n    return term.casefold() in text.casefold()",
)
NAMES = "Halo Ember Sora Link Echo Mist Loop Helio Brook Bento Ridge Iris Clay Drift Lumen Tick".split()


def subjects():
    text = Path(__file__).with_name("subjects.txt").read_text(encoding="utf-8")
    result = {}
    for section in text.strip().split("\n\n"):
        lang, topics, products, features = section.splitlines()
        values = [line.split("|") for line in (topics, products, features)]
        if lang in result or any(len(set(v)) != 16 or "" in v for v in values):
            raise ValueError(f"Invalid input table for {lang}")
        result[lang] = values
    return result


def clock(minutes):
    return f"{minutes // 60:02}:{minutes % 60:02}"


def block(text):
    return "\n```\n" + text + "\n```\n"


def materials(i, local):
    topics, products, features = local
    rng = Random(6200 + i)
    start = 360 + 31 * i
    hub = start + rng.randint(22, 70)
    early = hub + 8 + i
    late = hub + 28 + i * 2
    timetable = (
        f"A→B {clock(start)}–{clock(hub)} | B→C {clock(early)}–{clock(early + 38)}"
        f" | B→C {clock(late)}–{clock(late + 31)}"
    )
    a = 450 + 17 * i
    availability = (
        f"A {clock(a)}–{clock(a + 150)}; B {clock(a + 45)}–{clock(a + 165 - i * 3)}; "
        f"C {clock(a + 20)}–{clock(a + 100 + i * 2)}"
    )
    service = ["orders", "search", "queue", "images"][i % 4]
    logs = ["time service status latency_ms"]
    for j, status in enumerate([200, 200, 503, 504, 200, 200]):
        ms = rng.randint(30, 180) if status == 200 else rng.randint(480, 3800)
        logs.append(
            f"{clock(start + j)}:00Z {service if j % 2 else 'edge'} {status} {ms}"
        )
    sales = ["date,region,units,revenue"]
    for day in (1, 2, 4, 5):
        for region in ("North", "South", "West"):
            units = rng.randint(0, 34)
            sales.append(
                f"2025-{i % 12 + 1:02}-{day:02},{region},{units},{units * rng.randint(5, 20)}"
            )
    energy = ["month,building_A_kWh,building_B_kWh,building_C_kWh"]
    for m in range(1, 13):
        energy.append(
            f"2025-{m:02},"
            + ",".join(str(rng.randint(180, 420) + k * m) for k in (3, -6, 9))
        )
    return (
        timetable,
        f"“{REVIEWS[i]}”",
        topics[i],
        f"“Order R{42100 + i}. {COMPLAINTS[i]}”",
        availability,
        f"“{NOTICES[i]}”",
        block(FUNCTIONS[i]),
        block("\n".join(logs)),
        block("\n".join(sales)),
        f"{NAMES[i]} ({products[i]})",
        block("\n".join(energy)),
        features[i],
    )
