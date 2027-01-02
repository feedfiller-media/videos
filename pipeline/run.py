"""Daily video job: renders two '1 cut vs 1000 cuts' videos, places them in the repo root and writes plan.json.
usage: python3 pipeline/run.py YYYY-MM-DD
Rendering both fruits in parallel takes about 45 to 60 minutes on 2 CPU cores."""
import sys, os, json, random, subprocess, shutil, datetime, concurrent.futures as cf

HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.dirname(HERE)
# only bold, instantly recognisable fruits (red ones performed best); tag = TikTok hashtag, emoji for the caption
FRUITS = [
    ("stromboli", "stromboli", "\U0001F355"), ("caprese", "caprese", "\U0001F345"),
    ("ruby", "ruby", "\U0001F48E"), ("bowling", "bowlingball", "\U0001F3B3"),
    ("victoriasponge", "victoriasponge", "\U0001F370"), ("baseball", "baseball", "\u26BE"), ("cricketball", "cricketball", "\U0001F3CF"), ("candle", "candle", "\U0001F56F\uFE0F"),
    ("grape", "grape", "\U0001F347"), ("gumball", "gumball", "\U0001F36C"),
    ("redcurrant", "redcurrant", "\U0001F534"), ("rubberbandball", "rubberbandball", "\U0001F534"),
    ("meatball", "meatball", "\U0001F35D"), ("bouncyball", "bouncyball", "\U0001F534"),
    ("golfball", "golfball", "\u26F3"), ("truffle", "truffle", "\U0001F36B"),
    ("avocado", "avocado", "\U0001F951"), ("geode", "geode", "\U0001F48E"),
    ("arancini", "arancini", "\U0001F359"), ("passionfruit", "passionfruit", "\U0001F49C"),
    ("filetmignon", "filetmignon", "\U0001F969"), ("strudel", "strudel", "\U0001F352"),
    ("enchilada", "enchilada", "\U0001F336\uFE0F"), ("pbj", "pbj", "\U0001F95C"),
    ("breakfastsandwich", "breakfastsandwich", "\U0001F373"), ("summerroll", "summerroll", "\U0001F990"),
    ("meatballsub", "meatballsub", "\U0001F96A"), ("blt", "blt", "\U0001F953"),
    ("sub", "sub", "\U0001F956"), ("kebab", "kebab", "\U0001F959"),
    ("bagel", "bagel", "\U0001F96F"), ("chickensandwich", "chickensandwich", "\U0001F357"),
    ("burrito", "burrito", "\U0001F32F"), ("pancakes", "pancakes", "\U0001F95E"),
    ("clubsandwich", "clubsandwich", "\U0001F96A"), ("yulelog", "yulelog", "\U0001F384"),
    ("burger", "burger", "\U0001F354"), ("present", "christmaspresent", "\U0001F381"),
    ("mango", "mango", "\U0001F96D"), ("bresaola", "bresaola", "\U0001F969"),
    ("persimmon", "persimmon", "\U0001F9E1"), ("picanha", "picanha", "\U0001F969"),
    ("strawberryicecream", "strawberryicecream", "\U0001F353"), ("lamington", "lamington", "\U0001F370"),
    ("cantaloupe", "cantaloupe", "\U0001F348"), ("brisket", "brisket", "\U0001F525"),
    ("pepperoni", "pepperoni", "\U0001F355"), ("roastbeef", "roastbeef", "\U0001F969"),
    ("crabstick", "crabstick", "\U0001F980"), ("pastrami", "pastrami", "\U0001F96A"),
    ("hotdog", "hotdog", "\U0001F32D"), ("primerib", "primerib", "\U0001F969"),
    ("lobster", "lobstertail", "\U0001F99E"), ("cornedbeef", "cornedbeef", "\U0001F969"),
    ("papaya", "papaya", "\U0001F9E1"), ("coppa", "coppa", "\U0001F969"),
    ("guava", "guava", "\U0001F497"), ("pancetta", "pancetta", "\U0001F953"),
    ("strawberry", "strawberry", "\U0001F353"), ("cherry", "cherry", "\U0001F352"), ("pomegranate", "pomegranate", ""),
    ("tomato2", "tomato", "\U0001F345"), ("apple", "apple", "\U0001F34E"), ("lychee", "lychee", ""),
    ("strawberry", "strawberry", "\U0001F353"), ("orange", "orange", "\U0001F34A"),
    ("plum", "plum", ""), ("pepper", "pepper", "\U0001FAD1"),
    ("bloodorange", "bloodorange", "\U0001F534"), ("grapefruit", "grapefruit", ""),
    ("redonion", "redonion", "\U0001F9C5"), ("cheese", "cheese", "\U0001F9C0"),
    ("raspberry", "raspberry", "\u2764\ufe0f"), ("jawbreaker", "jawbreaker", "\U0001F36C"),
    ("radish", "radish", "\u2764\ufe0f"), ("cakepop", "cakepop", "\U0001F382"),
    ("beet", "beetroot", "\u2764\ufe0f"), ("scotchegg", "scotchegg", "\U0001F95A"),
    ("fig", "fig", "\U0001F49C"), ("pricklypear", "pricklypear", "\U0001F335"),
    ("rambutan", "rambutan", "\u2764\ufe0f"), ("candyapple", "candyapple", "\U0001F36D"),
    ("donut", "donut", "\U0001F369"), ("mochi", "mochi", "\U0001F361"),
    ("cake", "cake", "\U0001F370"), ("sand", "kineticsand", "\U0001F308"),
    ("cheesecake", "cheesecake", "\U0001F353"), ("neapolitan", "neapolitan", "\U0001F368"),
    ("lasagna", "lasagna", "\U0001F345"), ("turkishdelight", "turkishdelight", "\U0001F338"),
    ("salmon", "salmon", "\U0001F363"), ("shortcake", "shortcake", "\U0001F353"),
    ("tuna", "tuna", "\U0001F41F"), ("battenberg", "battenberg", "\U0001F370"),
    ("rainbowcake", "rainbowcake", "\U0001F308"), ("wagyu", "wagyu", "\U0001F969"),
    ("bacon", "bacon", "\U0001F953"), ("moussecake", "moussecake", "\U0001F353"), ("redvelvet", "redvelvet", "\U0001F382"), ("salami", "salami", "\U0001F356"),
    ("swissroll", "swissroll", "\U0001F353"), ("wellington", "beefwellington", "\U0001F969"),
    ("sushi", "sushi", "\U0001F363"), ("ham", "ham", "\U0001F356"),
    ("cranberry", "cranberrysauce", "\U0001F983"), ("cherrypie", "cherrypie", "\U0001F352"),
    ("sando", "fruitsando", "\U0001F353"), ("deepdish", "pizza", "\U0001F355"),
    ("redcabbage", "redcabbage", "\U0001F96C"), ("crepecake", "crepecake", "\U0001F353"),
    ("strawberrytart", "strawberrytart", "\U0001F353"), ("macaron", "macaron", "\U0001F497"),
    ("trifle", "trifle", "\U0001F353"), ("candycane", "candycane", "\U0001F36C"),
    ("linzer", "linzertorte", "\U0001F967"), ("pannacotta", "pannacotta", "\U0001F36E"),
    ("millefeuille", "millefeuille", "\U0001F353"), ("tamarillo", "tamarillo", "\u2764\ufe0f"),
    ("tiramisu", "tiramisu", "\U0001F353"), ("mortadella", "mortadella", "\U0001F356"),
    ("chorizo", "chorizo", "\U0001F336"), ("blackforest", "blackforestcake", "\U0001F352"),
    ("earth", "earth", "\U0001F30D"), ("discoball", "discoball", "\U0001FAA9"),
]
NAMES = {"victoriasponge": "giant victoria sponge cake", "baseball": "giant baseball", "stromboli": "giant pepperoni stromboli", "caprese": "giant caprese sandwich", "ruby": "giant ruby", "bowlingball": "giant red bowling ball", "cricketball": "giant cricket ball", "candle": "giant red candle", "grape": "giant red grape", "gumball": "giant gumball", "redcurrant": "giant red currant", "rubberbandball": "giant rubber band ball", "meatball": "giant meatball", "bouncyball": "giant bouncy ball", "golfball": "giant golf ball", "truffle": "giant raspberry truffle", "avocado": "giant avocado", "geode": "giant amethyst geode", "arancini": "giant arancini", "passionfruit": "giant passion fruit", "filetmignon": "giant filet mignon", "strudel": "giant cherry strudel", "enchilada": "giant enchilada", "pbj": "giant PB&J sandwich", "breakfastsandwich": "giant breakfast sandwich", "summerroll": "giant shrimp summer roll", "meatballsub": "giant meatball sub", "blt": "giant BLT sandwich", "bagel": "giant salmon bagel", "chickensandwich": "giant crispy chicken sandwich", "sub": "giant italian sub", "kebab": "giant kebab wrap", "bloodorange": "blood orange", "redonion": "red onion", "cakepop": "cake pop", "scotchegg": "scotch egg", "pricklypear": "prickly pear", "candyapple": "candy apple", "kineticsand": "kinetic sand", "neapolitan": "neapolitan ice cream", "turkishdelight": "turkish delight", "shortcake": "strawberry shortcake", "battenberg": "battenberg cake", "rainbowcake": "rainbow cake", "wagyu": "wagyu beef", "moussecake": "strawberry mousse cake", "redvelvet": "red velvet cake", "swissroll": "strawberry swiss roll", "beefwellington": "beef wellington", "sushi": "sushi roll", "ham": "honey glazed ham", "cranberrysauce": "cranberry sauce", "cherrypie": "cherry pie", "fruitsando": "strawberry sando", "pizza": "deep dish pizza", "redcabbage": "red cabbage", "crepecake": "strawberry crepe cake", "strawberrytart": "strawberry tart", "macaron": "raspberry macaron", "trifle": "strawberry trifle", "candycane": "giant peppermint candy", "linzertorte": "linzer torte", "pannacotta": "raspberry panna cotta", "millefeuille": "strawberry mille-feuille", "tiramisu": "strawberry tiramisu", "blackforestcake": "black forest cake", "earth": "planet earth", "discoball": "disco ball", "roastbeef": "roast beef", "crabstick": "giant crab stick", "hotdog": "giant hot dog", "primerib": "prime rib", "lobstertail": "giant lobster tail", "cornedbeef": "corned beef", "coppa": "spicy coppa", "pancetta": "rolled pancetta", "brisket": "smoked brisket", "picanha": "picanha steak", "strawberryicecream": "strawberry ice cream", "lamington": "raspberry lamington", "clubsandwich": "giant club sandwich", "yulelog": "red velvet yule log", "burrito": "giant burrito", "pancakes": "giant pancake stack", "burger": "giant cheeseburger", "christmaspresent": "christmas present cake"}   # caption wording when it differs from the hashtag
END_TEXTS = ["Rate this from 1 to 10", "Would you still eat it?", "Which fruit should be next?", "Could you eat all of it?",
             "Be honest: how many cuts was that?", "Satisfying or not?", "Comment your score", "Would you try this?", "What should I cut next?"]

def render(slot, day_idx, date, rng):
    proj, tag, emo = FRUITS[(2 * day_idx + slot) % len(FRUITS)]
    want = os.environ.get(f"FRUIT_{slot + 1}")          # set by the daily analysis, e.g. FRUIT_1=apple
    if want: proj, tag, emo = next(f for f in FRUITS if f[0] == want or f[1] == want)
    work = os.path.join("/tmp", f"ff_{date}_{slot}"); shutil.rmtree(work, ignore_errors=True)
    shutil.copytree(os.path.join(HERE, "fruits", proj), work)
    end = os.environ.get(f"END_{slot + 1}") or rng.choice(END_TEXTS)
    env = dict(os.environ, END_TEXT=end, SIM_SEED=str(rng.randint(1, 9999)))
    base_yaw = {"cherry": 0.0, "pomegranate": 0.0, "tomato2": 0.0, "strawberry": -0.55, "lychee": -0.35, "apple": 0.45, "orange": 0.45, "plum": 0.3, "pepper": 0.3, "bloodorange": 0.45, "grapefruit": 0.45, "redonion": 0.45, "cheese": 0.45, "raspberry": 0.45, "jawbreaker": 0.45, "radish": 0.45, "cakepop": 0.45, "beet": 0.45, "scotchegg": 0.45, "fig": 0.45, "pricklypear": 0.45, "rambutan": 0.45, "candyapple": 0.45, "donut": 0.45, "mochi": 0.45, "cake": 0.35, "sand": 0.35, "cheesecake": 0.35, "neapolitan": 0.35, "lasagna": 0.35, "turkishdelight": 0.35, "salmon": 0.35, "shortcake": 0.35, "tuna": 0.35, "battenberg": 0.35, "rainbowcake": 0.35, "wagyu": 0.35, "bacon": 0.35, "moussecake": 0.35, "redvelvet": 0.35, "salami": 0.35, "swissroll": 0.35, "wellington": 0.35, "sushi": 0.35, "ham": 0.35, "cranberry": 0.35, "cherrypie": 0.35, "sando": 0.35, "deepdish": 0.35, "redcabbage": 0.45, "crepecake": 0.35, "strawberrytart": 0.35, "macaron": 0.40, "trifle": 0.35, "candycane": 0.35, "linzer": 0.35, "pannacotta": 0.35, "millefeuille": 0.35, "tamarillo": 0.3, "tiramisu": 0.35, "mortadella": 0.35, "chorizo": 0.35, "blackforest": 0.35, "earth": 0.45, "discoball": 0.45, "pepperoni": 0.35, "roastbeef": 0.35, "crabstick": 0.35, "pastrami": 0.35, "hotdog": 0.35, "primerib": 0.35, "lobster": 0.35, "cornedbeef": 0.35, "papaya": 0.35, "coppa": 0.35, "guava": 0.45, "pancetta": 0.35, "cantaloupe": 0.45, "brisket": 0.35, "mango": 0.35, "bresaola": 0.35, "persimmon": 0.45, "picanha": 0.35, "strawberryicecream": 0.35, "lamington": 0.35, "burger": 0.35, "present": 0.69, "clubsandwich": 0.5, "yulelog": 0.85, "burrito": 0.85, "pancakes": 0.45, "sub": 0.85, "kebab": 0.85, "bagel": 0.45, "chickensandwich": 0.45, "meatballsub": 0.85, "blt": 0.5, "breakfastsandwich": 0.45, "summerroll": 0.85, "enchilada": 0.85, "pbj": 0.5, "filetmignon": 0.85, "strudel": 0.85, "arancini": 0.45, "passionfruit": 0.45, "avocado": 0.45, "geode": 0.45, "golfball": 0.45, "truffle": 0.45, "meatball": 0.45, "bouncyball": 0.45, "redcurrant": 0.45, "rubberbandball": 0.45, "grape": 0.45, "gumball": 0.45, "cricketball": 0.45, "candle": 0.45, "ruby": 0.45, "bowling": 0.45, "stromboli": 0.85, "caprese": 0.85, "victoriasponge": 0.35, "baseball": 0.45}[proj]
    env["YAW_OVERRIDE"] = str(round(base_yaw + rng.uniform(-0.25, 0.25), 3))   # every video looks a bit different
    os.makedirs(os.path.join(work, "cache"), exist_ok=True)
    subprocess.run([sys.executable, "main_t.py"], cwd=work, env=env, check=True, stdout=subprocess.DEVNULL)
    subprocess.run([sys.executable, "audio_px.py"], cwd=work, env=env, check=True, stdout=subprocess.DEVNULL)
    out = os.path.join(REPO, f"{date}_{slot + 1}_{tag}.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", "video_silent.mp4", "-i", "audio_px.wav", "-map", "0:v", "-map", "1:a",
                    "-c:v", "libx264", "-preset", "medium", "-b:v", "2400k", "-maxrate", "2800k", "-bufsize", "5600k",
                    "-af", "loudnorm=I=-15:TP=-1.5:LRA=11", "-c:a", "aac", "-b:a", "160k", "-shortest", out], cwd=work, check=True)
    caption = f"1 cut vs 1000 cuts {NAMES.get(tag, tag)} {emo} {end} #satisfying #oddlysatisfying #{tag} #asmr #fyp".replace("  ", " ")
    return dict(slot=slot, time="12:45" if slot == 0 else "19:45", file=os.path.basename(out), fruit=tag, caption=caption)

if __name__ == "__main__":
    date = sys.argv[1] if len(sys.argv) > 1 else datetime.date.today().isoformat()
    day_idx = (datetime.date.fromisoformat(date) - datetime.date(2026, 11, 5)).days
    rng = random.Random(date)
    seeds = [random.Random(rng.random()) for _ in range(2)]
    with cf.ThreadPoolExecutor(2) as ex:
        plan = sorted(ex.map(lambda s: render(s, day_idx, date, seeds[s]), [0, 1]), key=lambda p: p["slot"])
    json.dump(dict(date=date, posts=plan), open(os.path.join(REPO, "plan.json"), "w"), indent=1)
    print(json.dumps(plan, indent=1))
