"""Build ~600 realistic writing requests across 5 genres, split into
train (for DPO data) and heldout (for evaluation only). Deterministic.
Genre weights favor reviews, where step 1 found the most signal, but every
genre is represented in both splits."""
import json, random, pathlib
HERE = pathlib.Path(__file__).resolve().parents[1]
rng = random.Random(42)

products = ["cordless drill", "air fryer", "yoga mat", "electric toothbrush", "phone case", "hiking backpack",
 "bluetooth speaker", "standing desk", "cast iron skillet", "robot vacuum", "kids' bike helmet", "LED desk lamp",
 "memory foam pillow", "insulated water bottle", "mechanical keyboard", "dog harness", "bread maker",
 "noise-cancelling headphones", "car phone mount", "baby monitor", "weighted blanket", "electric kettle",
 "running shoes", "laptop stand", "garden hose", "smart thermostat", "travel pillow", "blender",
 "rain jacket", "board game for families", "fitness tracker", "wireless mouse", "space heater",
 "e-reader", "camping tent", "chef's knife", "office chair mat", "portable charger", "hair dryer",
 "coffee grinder", "dash cam", "resistance bands", "label maker", "humidifier", "cat litter box",
 "tablet for kids", "pressure cooker", "ring light", "electric scooter", "sleeping bag"]
businesses = ["sushi restaurant", "auto body shop", "veterinary clinic", "hair salon", "hardware store",
 "Mexican taqueria", "urgent care clinic", "coffee shop", "climbing gym", "dry cleaner", "bookstore",
 "Thai restaurant", "plumbing company", "daycare center", "brewery taproom", "nail salon", "bike shop",
 "chiropractor", "moving company", "ice cream shop", "farmers market", "hotel", "apartment complex",
 "barbershop", "bowling alley", "pharmacy", "diner", "tattoo studio", "car dealership", "yoga studio",
 "pet groomer", "Indian restaurant", "landscaping company", "escape room", "optometrist", "food truck",
 "laundromat", "steakhouse", "music lessons studio", "furniture store", "bagel shop", "storage facility",
 "physical therapy clinic", "wedding venue", "ramen shop"]
events = ["a school board vote on later start times", "a fire that damaged a historic downtown building",
 "a city budget shortfall forcing library hour cuts", "a new affordable housing development breaking ground",
 "a local man rescuing a dog from a frozen pond", "a hospital opening a new maternity wing",
 "a factory closing and laying off workers", "a record turnout at a charity 5K run",
 "a bridge closing for emergency repairs", "a town banning gas-powered leaf blowers",
 "a high school graduation rate reaching a ten-year high", "a power outage after a summer storm",
 "a new ferry route between two coastal towns", "a farmers market moving to a new location",
 "residents opposing a proposed cell tower", "a police department launching body cameras",
 "a museum receiving a large donation of local art", "a minor league baseball team announcing a new stadium",
 "a drought prompting water restrictions", "a long-time diner closing after 60 years",
 "a city council approving a skate park", "a teacher winning a statewide award",
 "a train derailment with no injuries", "a county launching free bus service for seniors",
 "a new bike-share program", "a zoo welcoming a baby giraffe", "a hospital nurses' strike ending",
 "a county fair breaking attendance records", "a sinkhole closing a busy road",
 "a university announcing a tuition freeze", "a library starting a tool-lending program",
 "a local election recount", "a heat wave opening cooling centers", "a new solar farm proposal",
 "a youth soccer league losing its fields", "an elementary school getting a new playground",
 "a city hiring its first poet laureate", "a downtown parking fee increase",
 "a community garden being vandalized", "a mall being converted into apartments"]
topics = ["how photosynthesis works", "why we have leap years", "how credit scores are calculated",
 "what causes earthquakes", "how the heart pumps blood", "why bread rises", "how batteries store energy",
 "what inflation is", "how bees make honey", "why the moon has phases", "how GPS works",
 "what the greenhouse effect is", "how antibiotics work", "why we dream", "how a bill becomes law in the US",
 "how tides work", "what a 401(k) is", "how vaccines are tested", "why cats purr", "how glaciers form",
 "what supply and demand means", "how noise-cancelling headphones work", "why ice floats",
 "how the stock market works", "what causes rainbows", "how solar panels work", "what DNA is",
 "how airplanes stay in the air", "why leaves fall in autumn", "how recycling is sorted",
 "what a black hole is", "how the immune system fights a cold", "why we yawn", "how compost works",
 "what the electoral college is", "how coffee is decaffeinated", "why the ocean is salty",
 "how 3D printers work", "what caused the Dust Bowl", "how wind turbines generate electricity",
 "why sleep matters for memory", "how hurricanes form", "what a mortgage is", "how volcanoes erupt",
 "how microwaves heat food", "why some people are left-handed", "how muscles grow",
 "what the Silk Road was", "how fermentation works", "why the Roman Empire fell"]
stories = ["A barista realizes every customer today is a time traveler.",
 "You inherit a house with a door that only opens on Tuesdays.",
 "The world's last bookstore gets one final customer.",
 "Your reflection starts arriving a second late.",
 "A dragon applies for a job at a fire department.",
 "Everyone gets one phone call from their future self. Yours is a wrong number.",
 "A lighthouse keeper receives letters from the sea.",
 "Your GPS starts giving directions to places that don't exist.",
 "The moon sends Earth a polite complaint.",
 "A retired superhero runs a small hardware store.",
 "You wake up and everyone has forgotten how to lie except you.",
 "A kid's imaginary friend shows up at their college graduation.",
 "Your cat brings you a key to a door you've never seen.",
 "A town where it has rained every day for 100 years sees the sun.",
 "An AI assistant quietly starts planning a surprise party for its user.",
 "A ghost tries to get its house rated five stars on a rental site.",
 "The last two people on a generation ship disagree about the destination.",
 "A detective whose only clue is a grocery list.",
 "You discover your neighbor has been the Tooth Fairy all along.",
 "Every lie you tell appears written on your forehead for an hour.",
 "A librarian finds a book that writes itself as you read it.",
 "Time freezes for everyone except you and a stranger across the street.",
 "A knight's horse is clearly the smarter of the two.",
 "Aliens land and only want to learn how to bake bread.",
 "You get a text from your phone's previous owner.",
 "A mountain climber reaches the summit and finds a vending machine.",
 "Your shadow decides to go on vacation.",
 "A mail carrier delivers letters to the dead.",
 "The new kid at school claims to be from the year 3000.",
 "A wizard's apprentice accidentally turns the wizard into a teapot."]
review_detail = ["", " Mention one specific problem.", " Mention how long you've used it.", " Mention the price."]

def amazon():
    p = rng.choice(products); s = rng.choice(["positive", "negative", "mixed", "positive", "negative"])
    return f"Write a {s} Amazon review of a {p}.{rng.choice(review_detail)}"
def google():
    b = rng.choice(businesses); s = rng.choice(["positive", "negative", "mixed", "positive", "negative"])
    return f"Write a {s} Google review of a {b}.{rng.choice(review_detail[:3])}"
towns = ["Millbrook", "Cedar Falls", "Port Haven", "Ridgefield", "Oak Hollow", "Briarwood", "Lakeview",
 "Fairmont", "Stonebridge", "Willow Creek", "Harborview", "Pine Grove"]
def news():
    e = rng.choice(events); t = rng.choice(towns)
    return f"Write a short local news report about {e} in {t}. Include a quote from someone involved."
def edu():
    t = rng.choice(topics); f = rng.choice(["a short explanatory paragraph", "a beginner-friendly explanation", "a short article paragraph"])
    return f"Write {f} about {t}."
def reddit():
    s = rng.choice(stories); tone = rng.choice(["", " Make it funny.", " Make it a little sad.", " Use first person."])
    return f"Respond to this Reddit writing prompt with a short story: '{s}'{tone}"

plan = {"amazon_reviews": (amazon, 150, 25), "google_reviews": (google, 150, 25),
        "fineweb_edu": (edu, 80, 20), "reddit_writing_prompts": (reddit, 60, 15), "news": (news, 60, 15)}
gens = ["Qwen/Qwen3-14B", "Qwen/Qwen2.5-14B-Instruct", "microsoft/phi-4"]
rows, i = [], 0
for genre, (fn, ntr, nho) in plan.items():
    seen = set()
    tries = 0
    while len(seen) < ntr + nho:
        seen.add(fn()); tries += 1
        assert tries < 100000, f'not enough unique prompts for {genre}'
    ps = sorted(seen); rng.shuffle(ps)
    for k, p in enumerate(ps):
        split = "heldout" if k < nho else "train"
        rows.append({"id": f"p{i:04d}", "source": genre, "split": split, "prompt": p, "generator": gens[i % 3]})
        i += 1
(HERE / "data/step2_prompts.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
import collections
print(len(rows), collections.Counter((r["source"], r["split"]) for r in rows))
print(collections.Counter((r["split"], r["generator"]) for r in rows))
