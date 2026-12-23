"""Mask party names, MP names and ridings, and write PROCESSED_DIR/masked.parquet.

A classifier should learn how parties talk, not who they name. Each speech in
speeches.parquet gets a masked copy where these become [PARTY], [MP] and [RIDING]:
  - party names, short forms and nicknames
  - any MP's full name, "Mr./Ms./Hon." plus an MP's surname, and party leaders' surnames
  - ridings: compound names ("Kings—Hants") anywhere, but single places ("Halifax") only
    in phrases like "the member for Halifax", because places are also real content

Words such as "government" and "minister" stay: the government-vs-opposition control
model measures their effect. The rows are in the same order as speeches.parquet and share
its statement_id. Run with:  python -m src.mask
"""

import re
import time
import unicodedata
from concurrent.futures import ProcessPoolExecutor

import pyarrow as pa
import pyarrow.parquet as pq

from src.config import PROCESSED_DIR

IN_PATH = PROCESSED_DIR / "speeches.parquet"
OUT_PATH = PROCESSED_DIR / "masked.parquet"
WORKERS = 6

SCHEMA = pa.schema([
    ("statement_id", pa.int64()),
    ("n_party", pa.int32()),
    ("n_mp", pa.int32()),
    ("n_riding", pa.int32()),
    ("text_masked", pa.string()),
])

# --- Matching long lists of names -----------------------------------------------------

ACCENTS = {"a": "aàâä", "c": "cç", "e": "eéèêë", "i": "iîï", "o": "oôö", "u": "uùûü"}
ACCENTS |= {k.upper(): v.upper() for k, v in ACCENTS.items()}
DASH = r"\s?(?:—|–|--|-)\s?"


def plain(name: str) -> str:
    """Drop accents and use one kind of dash and apostrophe."""
    name = unicodedata.normalize("NFD", name)
    name = "".join(c for c in name if not unicodedata.combining(c))
    return re.sub(r"\s*(?:—|–|--|-)\s*", "-", name).replace("’", "'").strip()


def char_pattern(c: str, any_case: bool) -> str:
    chars = ACCENTS.get(c, c)
    if any_case and c.isalpha():
        chars += chars.swapcase()
    if len(chars) > 1:
        return f"[{chars}]"
    return {"-": DASH, "'": "['’]", " ": r"\s"}.get(c) or re.escape(c)


def word_start(alternatives) -> str:
    """Alternatives that must begin at the start of a word.

    Same as \\b(?:a|b|...), but the word check comes after the first letter. Python can
    then jump straight to the letters that matter, which is several times faster.
    """
    return "(?:" + "|".join(rf"{a[0]}(?<=\b.){a[1:]}" for a in alternatives) + ")"


def any_of(names, any_case: bool = False) -> str:
    """One regex matching any of the names, as a prefix tree so it stays fast.

    Accents, dashes and apostrophes may differ from the list; the longest name wins.
    With any_case, letters after the first may differ in case ("des" and "Des").
    """
    tree = {}
    for name in names:
        node = tree
        for c in plain(name):
            node = node.setdefault(c, {})
        node[""] = {}

    def build(node):
        branches = [char_pattern(c, any_case) + build(child) for c, child in node.items() if c]
        if not branches:
            return ""
        body = branches[0] if len(branches) == 1 else f"(?:{'|'.join(branches)})"
        return f"(?:{body})?" if "" in node else body

    return word_start(first + build(child) for c, child in tree.items()
                      for first in ACCENTS.get(c, c))


# --- Parties --------------------------------------------------------------------------

PARTY_NOUN = (r"(?:[Pp]art(?:y|ies)|members?|MPs?|colleagues?|caucus|critics?|leaders?|leadership|"
              r"government|opposition|motion|senators?|candidates?|platform|policy|policies)")
PARTY = re.compile(
    word_start([
        "Progressive Conservatives?", "Conservatives?", "Tory", "Tories", "PCs", "CPC", "LPC",
        "Liberals?", "Grits?",
        "NDP(?:ers?)?", r"N\.D\.P\.", "New Democrat(?:s|ic)?",
        "Bloc(?<!Eastern Bloc)(?<!Soviet Bloc)(?<!Communist Bloc)(?: Qu[ée]b[ée]coise?)?",
        "Bloquistes?", "BQ",
        "Parti Qu[ée]b[ée]cois", "P[ée]quistes?", "PQ", "Parti (?:lib[ée]ral|conservateur)",
        "Reformers?", r"Reform(?= Part(?:y|ies)\b)",
        "Canadian (?:Reform Conservative )?Alliance", r"Alliance(?= Party\b)",
        "Greens", rf"PC(?= {PARTY_NOUN}\b)", rf"Green(?= {PARTY_NOUN}\b)",
    ]) + r"(?: Part(?:y|ies)\b(?: of Canada\b)?)?(?!\w)"
)
# "Reform" and "Alliance" on their own were party names only while those parties sat.
# The exceptions are checked after the word itself is found, which is much faster.
BARE_REFORM = re.compile(
    r"\bReform\b" + "".join(rf"(?<!{w} Reform)" for w in (
        "Senate", "Tax", "Law", "Welfare", "Pension", "Security", "Electoral",
        "Parliamentary", "Regulatory", "Social", "Justice", "Sentencing",
    )) + r"(?! (?:Act|Bill|Commission|Committee|of|to|Package|Project)\b)"
)
BARE_ALLIANCE = re.compile(
    r"\bAlliance\b" + "".join(rf"(?<!{w} Alliance)" for w in (
        "Service", "Trucking", "Atlantic", "Northern", "Quebec", "Québec", "Canada",
    )) + r"(?! (?:of|Atlantis|Pipeline)\b)"
)
# Other parties often wrote these in lower case, sometimes mockingly.
LOWER_CASE_PARTY = re.compile(
    r"(?:conservative )?reform(?:ed)?[ -]+alliance\b(?: party\b)?|"
    r"(?:alliance )?reform party\b|alliance party\b"
)
LAST_REFORM_PARLIAMENT, ALLIANCE_PARLIAMENTS = 37, {36, 37}

# --- People ---------------------------------------------------------------------------

# Surnames that point to one party leader on their own.
LEADERS = [
    "Harper", "Trudeau", "Chrétien", "Mulroney", "Duceppe", "Layton", "Mulcair", "Poilievre",
    "Scheer", "O'Toole", "Ignatieff", "Dion", "Blanchet", "Carney", "Bouchard", "McDonough",
    "Charest", "Broadbent", "Diefenbaker", "Jagmeet", "Singh", "Parizeau",
]
# Surnames that are common words or names: only with a party or government word after them.
SHARED_SURNAMES = ["Martin", "Manning", "Day", "Clark", "Campbell", "Turner", "Pearson", "Rae"]
# Leaders who were not MPs in this period, so are not in the data.
EXTRA_NAMES = [
    "Brian Mulroney", "Kim Campbell", "Ed Broadbent", "John Turner", "Joe Clark",
    "Pierre Elliott Trudeau", "Pierre Trudeau", "Lester Pearson", "Lester B. Pearson",
    "John Diefenbaker", "Tommy Douglas", "David Lewis", "Annamie Paul", "Avi Lewis",
    "Jacques Parizeau", "René Lévesque", "Pauline Marois", "Bernard Landry",
]
# "Mr. Speaker" is the chair, not the MP Ray Speaker.
NOT_SURNAMES = {"Speaker"}
INITIAL = re.compile(r" (?:[A-Z]\.)+(?= )")

# --- Ridings --------------------------------------------------------------------------

def either_case(words):
    return [f"{first}{w[1:]}" for w in words for first in (w[0].upper(), w[0])]


REFERS_TO_MEMBER = (
    word_start(["MPs?", *either_case([
        "members?", "colleagues?", "friends?", "minister", "riding", "constituency", "constituents",
    ])]) + "(?: of [Pp]arliament)? (?:for|from|of|in) "
)
CAP_WORD = r"[A-ZÀ-ÖØ-Þ][\w'’]*"
PLACE = rf"(?:St\. )?{CAP_WORD}(?:[ '’-](?:{CAP_WORD}|de|des|du|la|le|and the)(?!\w))*"
# Ridings missing from the list, such as renamed ones: any place after "member for", and
# compound names after "member from" ("members from Alberta" is not about a riding).
UNLISTED_RIDING = re.compile(
    "(" + word_start(either_case(["members?", "colleagues?"])) + " )"
    rf"(for {PLACE}(?:(?:—|–|--){PLACE})*|from {PLACE}(?:(?:—|–|--){PLACE})+)"
)
PROVINCES = {
    "Ontario", "Quebec", "British Columbia", "Alberta", "Manitoba", "Saskatchewan",
    "Nova Scotia", "New Brunswick", "Prince Edward Island", "Newfoundland",
}


class Masker:
    def __init__(self, mp_names, ridings):
        full, surnames = set(EXTRA_NAMES), set()
        for name in mp_names:
            short = INITIAL.sub("", name)
            full |= {name, short}
            surnames.add(short.split(" ", 1)[-1])
        surnames -= NOT_SURNAMES

        end = r"(?!\w)"
        titles = word_start(["Mr", "Mrs", "Ms", "Miss", "Mme", "Hon", "Dr"])
        self.full_name = re.compile(any_of(full) + end)
        self.titled = re.compile(rf"({titles}\.? ){any_of(surnames)}{end}")
        self.leader = re.compile(any_of(LEADERS) + end)
        prime_ministers = "|".join(
            rf"{n}(?<=Prime Minister {n})" for n in ("Martin", "Clark", "Campbell", "Turner")
        )
        self.shared = re.compile(
            rf"(?:{prime_ministers}){end}|{any_of(SHARED_SURNAMES)}(?="
            r"(?:['’]s?)? (?:government|administration|era|years|Liberals?|Conservatives?|"
            r"Tories|Reformers?|budgets?)\b)"
        )
        # "Members from Quebec" means the province, though Québec and Ontario were ridings too.
        ridings = {r for r in ridings if plain(r) not in PROVINCES}
        compound = {r for r in ridings if re.search(r"—|–|--", r)}
        self.compound = re.compile(any_of(compound, any_case=True) + end)
        self.referred = re.compile(rf"({REFERS_TO_MEMBER})(?:the )?{any_of(ridings)}(?![\w—-])")

    def __call__(self, text: str, parliament: int) -> tuple[str, int, int, int]:
        n_mp = n_riding = n_party = 0
        # Ridings first: some contain people's names, such as Pierre-Boucher.
        text, n = self.compound.subn("[RIDING]", text)
        n_riding += n
        text, n = self.referred.subn(r"\1[RIDING]", text)
        n_riding += n
        text, n = UNLISTED_RIDING.subn(r"\1for [RIDING]", text)
        n_riding += n

        text, n = self.full_name.subn("[MP]", text)
        n_mp += n
        text, n = self.titled.subn(r"\1[MP]", text)
        n_mp += n
        for pattern in (self.shared, self.leader):
            text, n = pattern.subn("[MP]", text)
            n_mp += n

        text, n = PARTY.subn("[PARTY]", text)
        n_party += n
        if parliament <= LAST_REFORM_PARLIAMENT:
            for pattern in (LOWER_CASE_PARTY, BARE_REFORM):
                text, n = pattern.subn("[PARTY]", text)
                n_party += n
        if parliament in ALLIANCE_PARLIAMENTS:
            text, n = BARE_ALLIANCE.subn("[PARTY]", text)
            n_party += n
        return text, n_party, n_mp, n_riding


# --- Pipeline -------------------------------------------------------------------------

_masker = None


def init_worker(masker_args) -> None:
    global _masker
    _masker = Masker(*masker_args)


def mask_row_group(i: int) -> pa.Table:
    t = pq.ParquetFile(IN_PATH).read_row_group(i, columns=["statement_id", "parliament", "text"])
    rows = [_masker(text, p) for text, p in
            zip(t.column("text").to_pylist(), t.column("parliament").to_pylist())]
    text, n_party, n_mp, n_riding = zip(*rows)
    return pa.table(
        [t.column("statement_id"), n_party, n_mp, n_riding, text], schema=SCHEMA
    )


def main() -> None:
    start = time.time()
    source = pq.ParquetFile(IN_PATH)
    names = pq.read_table(IN_PATH, columns=["politician_name", "riding"])
    args = tuple(names.column(c).unique().to_pylist() for c in names.column_names)
    tmp_path = OUT_PATH.with_suffix(".parquet.tmp")

    with (ProcessPoolExecutor(WORKERS, initializer=init_worker, initargs=(args,)) as pool,
          pq.ParquetWriter(tmp_path, SCHEMA, compression="zstd") as writer):
        for table in pool.map(mask_row_group, range(source.num_row_groups)):
            writer.write_table(table)

    check(tmp_path)
    tmp_path.replace(OUT_PATH)  # only replace the old file once the new one passes
    print(f"Wrote {OUT_PATH} in {time.time() - start:.0f}s")


def check(path) -> None:
    """Fail loudly if the rows do not line up with speeches.parquet."""
    ids = pq.read_table(IN_PATH, columns=["statement_id"]).column(0)
    out = pq.read_table(path, columns=["statement_id", "n_party", "n_mp", "n_riding"])
    assert out.column("statement_id").equals(ids), "rows do not match speeches.parquet"
    df = out.to_pandas()
    print(f"{len(df):,} speeches")
    for c in ("n_party", "n_mp", "n_riding"):
        print(f"  {c[2:]:<7} {df[c].sum():>9,} masked, in {(df[c] > 0).mean():.0%} of speeches")


if __name__ == "__main__":
    main()
