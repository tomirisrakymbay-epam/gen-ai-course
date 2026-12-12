"""Authoring source of the evaluation set (run once; the produced JSONL files are frozen).

Every question is written for a real trip-planning need and labelled with the guide chunks
that contain the evidence. Gold labels are *evidence groups*: a list of groups, each group a
set of interchangeable chunk ids (any one of them satisfies that piece of evidence).

    "CH.gt|CH.ov ; KO.gt"  ->  [["03-charyn-canyon#getting-there", "03-charyn-canyon#overview"],
                                ["04-kolsai-kaindy#getting-there"]]

The pool is split 30 % dev / 70 % test, stratified by category, with a fixed seed, so the
split is random and not hand-picked. Dev is used for diagnosis and tuning; test is only
used to report results.

Usage: python eval/dataset/build_dataset.py   (rewrites dev.jsonl / test.jsonl)
"""
import hashlib
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
SEED = 20261209
DEV_SHARE = 0.30

DOCS = {
    "AL": "01-almaty", "AS": "02-astana", "CH": "03-charyn-canyon", "KO": "04-kolsai-kaindy",
    "BAL": "05-big-almaty-lake", "TU": "06-turkistan", "SH": "07-shymbulak-skiing", "MA": "08-mangystau",
    "BU": "09-burabay", "KA": "10-altai-katon-karagay", "FO": "11-kazakh-cuisine", "PR": "12-getting-around-practical",
}
SECTIONS = {
    "ov": "overview", "hi": "highlights", "pt": "practical-tips", "gt": "getting-there", "vt": "visiting-tips",
    "se": "season-and-conditions", "sd": "signature-dishes", "dr": "drinks", "ti": "tips",
    "em": "entry-and-money", "tr": "transport", "sc": "staying-connected-and-safe",
}


def gold(spec: str) -> list[list[str]]:
    groups = []
    for grp in spec.split(";"):
        ids = []
        for item in grp.split("|"):
            d, s = item.strip().split(".")
            ids.append(f"{DOCS[d]}#{SECTIONS[s]}")
        groups.append(ids)
    return groups


# ---------------------------------------------------------------- direct: single turn, destination named
DIRECT = [
    ("How do I get to Charyn Canyon from Almaty?", "CH.gt"),
    ("How far is Charyn Canyon from Almaty?", "CH.ov|CH.gt"),
    ("What is the Valley of Castles in Charyn Canyon?", "CH.ov"),
    ("When is the best time to visit Charyn Canyon?", "CH.vt"),
    ("What should I bring for a hike in Charyn Canyon?", "CH.vt"),
    ("Can I swim in the Kolsai Lakes?", "KO.vt"),
    ("Where can I stay overnight near the Kolsai Lakes?", "KO.gt"),
    ("Do I need a permit to visit the third Kolsai lake?", "KO.vt"),
    ("Why are there trees standing in Lake Kaindy?", "KO.ov"),
    ("Is swimming allowed at Big Almaty Lake?", "BAL.vt"),
    ("How do I get to Big Almaty Lake? Can I drive my own car?", "BAL.gt"),
    ("How high is Big Almaty Lake?", "BAL.ov"),
    ("What are the main sights in Almaty?", "AL.hi"),
    ("How do I pay for public transport in Almaty?", "AL.pt"),
    ("When was Almaty the capital of Kazakhstan?", "AL.ov"),
    ("What are the top attractions in Astana?", "AS.hi"),
    ("When was Astana called Nur-Sultan?", "AS.ov"),
    ("How cold does Astana get in winter?", "AS.pt"),
    ("What is the Khoja Ahmed Yasawi Mausoleum?", "TU.ov|TU.hi"),
    ("How do I get to Turkistan?", "TU.gt"),
    ("What archaeological sites are near Turkistan?", "TU.hi"),
    ("When is the ski season at Shymbulak?", "SH.se"),
    ("Can I rent ski equipment at Shymbulak?", "SH.pt"),
    ("How do I get up to Shymbulak from Medeu?", "SH.ov"),
    ("How long does it take to get from central Almaty to Shymbulak?", "SH.pt"),
    ("What can I see in Mangystau?", "MA.ov"),
    ("Where do Mangystau tours start and what transport do I need?", "MA.gt"),
    ("What should I pack for a Mangystau desert trip?", "MA.vt"),
    ("What is Beket-Ata in Mangystau?", "MA.ov"),
    ("How far is Burabay from Astana?", "BU.ov|BU.gt"),
    ("What is there to do at Burabay in summer?", "BU.vt"),
    ("How do I get to Katon-Karagay National Park?", "KA.gt"),
    ("When is the best time to visit Katon-Karagay in the Altai?", "KA.vt"),
    ("What is beshbarmak?", "FO.sd"),
    ("What is kumys and what does it taste like?", "FO.dr"),
    ("Do I need a visa to visit Kazakhstan?", "PR.em"),
    ("What currency is used in Kazakhstan?", "PR.em"),
]

# ---------------------------------------------------------------- paraphrase: no canonical name, descriptive / colloquial
PARAPHRASE = [
    ("Where is the lake with sunken trees sticking out of the water?", "KO.ov"),
    ("Is there a red rock canyon I can visit on a day trip from the old capital?", "CH.ov|CH.gt"),
    ("Where can I go skiing in Kazakhstan?", "SH.ov|SH.se"),
    ("What is the national dish of Kazakhstan?", "FO.sd"),
    ("Where can I try fermented camel milk?", "FO.dr"),
    ("Which desert region has a valley full of giant stone balls?", "MA.ov"),
    ("I want to see a famous mausoleum from the Timurid era that is a UNESCO site", "TU.ov"),
    ("Where can I find a pine-forest lake resort in the north of the country?", "BU.ov"),
    ("Is it OK to tip waiters, and how much?", "FO.ti"),
    ("Is it easy to eat out as a vegetarian?", "FO.ti"),
    ("Where can I buy a local SIM card?", "PR.sc"),
    ("Are credit cards accepted or should I carry cash?", "PR.em"),
    ("What's the quickest way to travel between the two biggest cities?", "PR.tr|AS.pt"),
    ("Which ski area has slopes for beginners?", "SH.se"),
    ("Where can I see glaciers and alpine meadows on horseback?", "KA.ov"),
    ("Is there a hot spring or spa area in the eastern mountains?", "KA.vt"),
    ("Which city has a giant tent-shaped shopping centre?", "AS.hi"),
    ("Where is the tower with an observation deck that symbolises the capital?", "AS.hi"),
    ("Where can I take a cable car for views over the city?", "AL.hi"),
    ("Which market is good for dried fruit and spices?", "AL.hi"),
    ("Where can I go ice skating at high altitude?", "AL.hi"),
    ("Is there a turquoise reservoir in the mountains close to the city that I can visit?", "BAL.ov"),
    ("Which mountain lake supplies drinking water and has restricted access?", "BAL.gt"),
    ("Are there any underground mosques worth visiting?", "TU.hi|MA.ov"),
    ("Is the country safe for tourists?", "PR.sc"),
    ("When should I avoid travelling because of the harsh winter?", "PR.sc|AS.pt"),
    ("Are overnight sleeper trains a good option for long distances?", "PR.tr"),
    ("Which place is called the Switzerland of Kazakhstan?", "BU.ov"),
    ("What fried dough snack is served with tea?", "FO.sd"),
    ("Where can I sleep in a yurt camp under a dark sky?", "MA.vt"),
    ("How do people usually reach nature sights without their own car?", "PR.tr"),
    ("Which mountain lake trip needs an overnight stay because it is around 300 km away?", "KO.gt"),
    ("Where in the desert near the Caspian can I see white and pink cliffs?", "MA.ov"),
    ("Which pilgrimage site in the south has a huge unfinished portal with turquoise tiles?", "TU.hi"),
    ("What horse-meat delicacies should I try?", "FO.sd"),
    ("Where can I see the futuristic capital's mosque, one of the largest in Central Asia?", "AS.hi"),
]

# ---------------------------------------------------------------- follow-up: multi-turn chat, the destination is in earlier turns
FOLLOW_UP = [
    (["Tell me about Charyn Canyon."], "How do I get there from Almaty?", "CH.gt"),
    (["I'm thinking of visiting the Kolsai Lakes."], "Can I swim in them?", "KO.vt"),
    (["What is Big Almaty Lake like?"], "Can I drive there in my own car?", "BAL.gt"),
    (["What are the main sights in Astana?"], "When is the best time to go?", "AS.pt"),
    (["Tell me about Shymbulak."], "When does the season start and end?", "SH.se"),
    (["What is there to see in Mangystau?"], "What is the nearest city with an airport?", "MA.gt"),
    (["Tell me about Burabay National Park."], "How long is the drive?", "BU.gt"),
    (["I'd like to go hiking in Katon-Karagay."], "Do I need a permit?", "KA.vt"),
    (["What is the Khoja Ahmed Yasawi Mausoleum?"], "Is there a dress code when visiting?", "TU.gt"),
    (["What should I see in Almaty?"], "How do I get around the city?", "AL.pt|PR.tr"),
    (["Tell me about Charyn Canyon.", "How do I get there?"], "What should I bring?", "CH.vt"),
    (["I want to visit Lake Kaindy."], "How far is it from Almaty and where can I sleep?", "KO.gt"),
    (["Tell me about the Kolsai Lakes."], "What about Big Almaty Lake?", "BAL.ov"),
    (["How do I get to Charyn Canyon?"], "And to Turkistan?", "TU.gt"),
    (["When is the best time to visit Mangystau?"], "What about Katon-Karagay?", "KA.vt"),
    (["Can I swim in Big Almaty Lake?"], "And in the Kolsai Lakes?", "KO.vt"),
    (["What should I see in Astana?"], "How far is Burabay from there?", "BU.ov|BU.gt"),
    (["Tell me about Shymbulak.", "Can I rent skis there?"], "Is it busy on weekends?", "SH.pt"),
    (["I'm planning a trip to Mangystau."], "Will my phone have signal there?", "MA.vt"),
    (["Tell me about Turkistan."], "What else is nearby if I have more time?", "TU.hi"),
    (["What is beshbarmak?"], "What drinks go with it?", "FO.dr"),
    (["Do I need a visa for Kazakhstan?"], "What about money, can I use my card?", "PR.em"),
    (["Tell me about Burabay."], "Is it worth going in winter?", "BU.vt"),
    (["Tell me about Astana.", "Now tell me about Almaty."], "When is the best season to visit?", "AL.pt"),
    (["Tell me about Charyn Canyon.", "What about the Kolsai Lakes?"], "How do I get there?", "KO.gt"),
    (["Where can I go skiing near Almaty?"], "How long does it take to get there from the city centre?", "SH.pt"),
    (["Which place is called the Switzerland of Kazakhstan?"], "How do I get there from Astana?", "BU.gt"),
    (["What is the national dish?"], "Is it easy to find vegetarian food?", "FO.ti"),
    (["Tell me about the Altai mountains in Kazakhstan."], "Which city do I fly into?", "KA.gt"),
    (["I'm going to Astana in January."], "How cold will it be?", "AS.pt"),
    (["What is there to see in Turkistan?"], "How do I get there and when should I go?", "TU.gt"),
    (["Tell me about Lake Kaindy."], "Why are the trees in the water?", "KO.ov"),
    (["How do I get to Mangystau?"], "Do the tours include camping?", "MA.vt"),
    (["Tell me about Big Almaty Lake."], "Is it crowded?", "BAL.vt"),
    (["I want to see the Valley of Castles."], "How long is the walk to the river?", "CH.vt"),
    (["What can I do in Almaty?", "And in Astana?"], "What is the Baiterek?", "AS.hi"),
]

# ---------------------------------------------------------------- multi-destination / multi-aspect: one evidence group per need
MULTI = [
    ("Which is closer to Almaty, Charyn Canyon or the Kolsai Lakes?", "CH.ov|CH.gt ; KO.gt"),
    ("Compare the best seasons for Charyn Canyon and Mangystau.", "CH.vt ; MA.vt"),
    ("Plan 3 days in Almaty with day trips to Charyn Canyon and Big Almaty Lake.", "AL.hi ; CH.gt|CH.ov ; BAL.gt|BAL.ov"),
    ("Can I swim at Big Almaty Lake or the Kolsai Lakes?", "BAL.vt ; KO.vt"),
    ("Which needs a border-zone permit: the Kolsai Lakes or Katon-Karagay?", "KO.vt ; KA.vt"),
    ("I have a week: Astana, Burabay and Almaty. What should I see in each?", "AS.hi ; BU.ov|BU.vt ; AL.hi"),
    ("How do I get from Astana to Burabay, and then fly to Almaty?", "BU.gt ; PR.tr|AS.pt"),
    ("Compare Shymbulak and Burabay for a winter trip.", "SH.se|SH.ov ; BU.vt"),
    ("What are the underground mosques in Turkistan and Mangystau?", "TU.hi ; MA.ov"),
    ("Is Mangystau or Katon-Karagay better for remote hiking with camping?", "MA.vt ; KA.ov"),
    ("Which city is the capital now, Almaty or Astana, and when did it change?", "AS.ov ; AL.ov"),
    ("Plan a trip: Turkistan's mausoleum and a Mangystau desert tour. How do I reach each?", "TU.gt ; MA.gt"),
    ("What should I eat in Almaty, and what is the Green Bazaar like?", "FO.sd ; AL.hi"),
    ("How long is the drive to Charyn Canyon compared with Burabay?", "CH.gt ; BU.gt"),
    ("Which lakes allow swimming: Burabay, Big Almaty Lake or Kolsai?", "BU.vt ; BAL.vt ; KO.vt"),
    ("Compare the altitudes of Big Almaty Lake and Shymbulak.", "BAL.ov ; SH.ov"),
    ("What's the best month to visit Katon-Karagay and the Kolsai Lakes?", "KA.vt ; KO.vt"),
    ("Which is better for photography: Charyn Canyon or Big Almaty Lake?", "CH.ov|CH.vt ; BAL.ov|BAL.vt"),
    ("I'm visiting Almaty in winter - can I ski at Shymbulak and what else is there?", "SH.se|SH.ov ; AL.hi"),
    ("Tell me how to get to Mangystau and what to try from Kazakh cuisine.", "MA.gt ; FO.sd"),
    ("How do I get from Almaty to Astana and what should I see there?", "PR.tr|AS.pt ; AS.hi"),
    ("Do I need a visa, and how do I get to Turkistan?", "PR.em ; TU.gt"),
    ("Plan a 5-day loop: Kolsai Lakes, Lake Kaindy and Charyn Canyon.", "KO.gt|KO.ov ; CH.gt|CH.ov"),
    ("Compare Astana and Almaty weather: which is colder in winter?", "AS.pt ; AL.pt"),
    ("Where can I see Zhumbaktas and the Baiterek Tower?", "BU.ov ; AS.hi"),
    ("Is Turkistan or Charyn Canyon too hot in summer?", "TU.gt ; CH.vt"),
    ("What is the Valley of Balls, and what is the Valley of Castles?", "MA.ov ; CH.ov"),
    ("Which is more remote, Katon-Karagay or Mangystau, and how many days do I need for each?", "KA.gt ; MA.gt"),
    ("Can I do Big Almaty Lake and Shymbulak in one day from Almaty?", "BAL.gt|BAL.ov ; SH.pt|SH.ov"),
    ("What drinks should I try, and do I need cash in rural areas?", "FO.dr ; PR.em"),
    ("Turkistan or Astana: which has the more impressive architecture?", "TU.hi|TU.ov ; AS.ov|AS.hi"),
    ("How do I get to the Kolsai Lakes, what should I pack for cold nights, and is a SIM card easy to get?", "KO.gt ; KO.vt ; PR.sc"),
    ("Compare Burabay and Katon-Karagay for horse trekking and nature.", "BU.ov ; KA.ov"),
    ("When is it too hot to visit Mangystau, Turkistan and Charyn Canyon?", "MA.vt ; TU.gt ; CH.vt"),
    ("Shymbulak or Medeu: what can I do at each?", "SH.ov|SH.se ; AL.hi"),
    ("Which is closer to Astana: Burabay or Charyn Canyon?", "BU.ov|BU.gt ; CH.ov|CH.gt"),
]

# ---------------------------------------------------------------- out of scope: the guides cannot answer; correct behaviour = no context
OUT_OF_SCOPE = [
    "What are the best hotels in Paris?",
    "How do I get a visa for Uzbekistan?",
    "Can you recommend a good laptop for programming?",
    "What's the capital of Australia?",
    "How do I cook Italian carbonara?",
    "What time does the Louvre open?",
    "Explain how a car engine works.",
    "What are the ski resorts in the Swiss Alps?",
    "Best beaches in Thailand?",
    "How much does a flight from London to New York cost?",
    "Who won the last football World Cup?",
    "Recommend a sushi restaurant in Tokyo.",
    "How do I renew my US passport?",
    "What is the population of Brazil?",
    "Tell me about the Grand Canyon in Arizona.",
    "Write a Python function to sort a list.",
    "What vaccines do I need for travelling to Kenya?",
    "Is the Eiffel Tower worth visiting?",
    "How do I apply for a Schengen visa?",
    "What is the exchange rate of the euro to the dollar?",
    "Suggest a hiking trail in the Rocky Mountains.",
    "What are the opening hours of Dubai Mall?",
    "How do I get from Bishkek to Lake Issyk-Kul?",
    "What's a good diet plan to lose weight?",
    "Tell me about the history of the Roman Empire.",
    "Which Tashkent restaurants serve the best plov?",
    "Recommend a scuba diving spot in Egypt.",
    "How do I reset my iPhone?",
]


def build() -> list[dict]:
    rows = []
    for i, (q, g) in enumerate(DIRECT, 1):
        rows.append({"id": f"direct-{i:02d}", "category": "direct", "history": [], "question": q, "gold": gold(g)})
    for i, (q, g) in enumerate(PARAPHRASE, 1):
        rows.append({"id": f"paraphrase-{i:02d}", "category": "paraphrase", "history": [], "question": q, "gold": gold(g)})
    for i, (h, q, g) in enumerate(FOLLOW_UP, 1):
        rows.append({"id": f"followup-{i:02d}", "category": "follow_up", "history": h, "question": q, "gold": gold(g)})
    for i, (q, g) in enumerate(MULTI, 1):
        rows.append({"id": f"multi-{i:02d}", "category": "multi_destination", "history": [], "question": q, "gold": gold(g)})
    for i, q in enumerate(OUT_OF_SCOPE, 1):
        rows.append({"id": f"oos-{i:02d}", "category": "out_of_scope", "history": [], "question": q, "gold": []})
    return rows


def split(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    rng = random.Random(SEED)
    dev, test = [], []
    for cat in dict.fromkeys(r["category"] for r in rows):
        items = [r for r in rows if r["category"] == cat]
        rng.shuffle(items)
        n_dev = round(len(items) * DEV_SHARE)
        dev += sorted(items[:n_dev], key=lambda r: r["id"])
        test += sorted(items[n_dev:], key=lambda r: r["id"])
    return dev, test


def main() -> None:
    import sys

    sys.path.insert(0, str(HERE.parent.parent))
    from rag.chunking import load_chunks

    valid = {c.chunk_id for c in load_chunks(HERE.parent.parent / "data" / "guides")}
    rows = build()
    bad = [(r["id"], cid) for r in rows for grp in r["gold"] for cid in grp if cid not in valid]
    assert not bad, f"unknown chunk ids: {bad}"
    assert len({r["question"] for r in rows}) == len(rows), "duplicate questions"
    dev, test = split(rows)
    for name, part in (("dev", dev), ("test", test)):
        path = HERE / f"{name}.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in part), encoding="utf-8")
        sha = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
        counts = {c: sum(r["category"] == c for r in part) for c in dict.fromkeys(r["category"] for r in part)}
        print(f"{name}: {len(part)} questions {counts} sha256={sha}")


if __name__ == "__main__":
    main()
