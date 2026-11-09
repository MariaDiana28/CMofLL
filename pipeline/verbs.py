"""Dutch verb inventory used by every part of the pipeline.

Each verb lists its real forms and the information needed to build the
regular ("weak") forms a learner could overgeneralise to:

- stem: the present-tense stem (loop, slaap, geef, lees).
- voice: "t" if 't kofschip gives -te/-t (t k f s ch p), else "d" (-de/-d).
  For stems spelled with f/s but underlyingly v/z (geef, lees) the voicing
  follows the infinitive (geven -> geefde), as in Dutch spelling rules.
- aux: perfect auxiliary in our frames ("heeft" or "is").
- compl: a complement that makes the action plausible without naming the verb.

Verbs whose stem is ambiguous for a weak form (gaan, doen, zien, staan,
slaan) or whose weak form collides with a real/dialect word (zitten -> zitte,
winnen -> winde, zeggen -> zegde) are left out on purpose.
"""

# lemma, pres3, past_sg, participle, stem, voice, aux, complement
IRREGULAR = [
    ("lopen", "loopt", "liep", "gelopen", "loop", "t", "is", "naar huis"),
    ("slapen", "slaapt", "sliep", "geslapen", "slaap", "t", "heeft", "in bed"),
    ("eten", "eet", "at", "gegeten", "eet", "t", "heeft", "een appel"),
    ("drinken", "drinkt", "dronk", "gedronken", "drink", "t", "heeft", "een glas melk"),
    ("zingen", "zingt", "zong", "gezongen", "zing", "d", "heeft", "een liedje"),
    ("springen", "springt", "sprong", "gesprongen", "spring", "d", "is", "over de plas"),
    ("vallen", "valt", "viel", "gevallen", "val", "d", "is", "op de grond"),
    ("komen", "komt", "kwam", "gekomen", "kom", "d", "is", "op bezoek"),
    ("kijken", "kijkt", "keek", "gekeken", "kijk", "t", "heeft", "naar de vogels"),
    ("lezen", "leest", "las", "gelezen", "lees", "d", "heeft", "een boek"),
    ("geven", "geeft", "gaf", "gegeven", "geef", "d", "heeft", "een kus aan mama"),
    ("nemen", "neemt", "nam", "genomen", "neem", "d", "heeft", "een koekje"),
    ("liggen", "ligt", "lag", "gelegen", "lig", "d", "heeft", "op de bank"),
    ("vliegen", "vliegt", "vloog", "gevlogen", "vlieg", "d", "is", "naar de boom"),
    ("zwemmen", "zwemt", "zwom", "gezwommen", "zwem", "d", "heeft", "in het zwembad"),
    ("rijden", "rijdt", "reed", "gereden", "rijd", "d", "heeft", "op zijn fiets"),
    ("blijven", "blijft", "bleef", "gebleven", "blijf", "d", "is", "thuis"),
    ("kruipen", "kruipt", "kroop", "gekropen", "kruip", "t", "is", "onder de tafel"),
    ("bijten", "bijt", "beet", "gebeten", "bijt", "t", "heeft", "in zijn boterham"),
    ("breken", "breekt", "brak", "gebroken", "breek", "t", "heeft", "een glas"),
    ("schrijven", "schrijft", "schreef", "geschreven", "schrijf", "d", "heeft", "een brief"),
    ("vinden", "vindt", "vond", "gevonden", "vind", "d", "heeft", "een mooie steen"),
    ("helpen", "helpt", "hielp", "geholpen", "help", "t", "heeft", "zijn zusje"),
    ("roepen", "roept", "riep", "geroepen", "roep", "t", "heeft", "de hond"),
    ("schieten", "schiet", "schoot", "geschoten", "schiet", "t", "heeft", "de bal in het doel"),
    ("trekken", "trekt", "trok", "getrokken", "trek", "t", "heeft", "aan het touw"),
    ("sluiten", "sluit", "sloot", "gesloten", "sluit", "t", "heeft", "het raam"),
    ("krijgen", "krijgt", "kreeg", "gekregen", "krijg", "d", "heeft", "een cadeautje"),
    ("brengen", "brengt", "bracht", "gebracht", "breng", "d", "heeft", "de krant"),
    ("denken", "denkt", "dacht", "gedacht", "denk", "t", "heeft", "aan oma"),
    ("kopen", "koopt", "kocht", "gekocht", "koop", "t", "heeft", "een ijsje"),
    ("zoeken", "zoekt", "zocht", "gezocht", "zoek", "t", "heeft", "zijn schoen"),
    ("weten", "weet", "wist", "geweten", "weet", "t", "heeft", "het antwoord"),
    ("vangen", "vangt", "ving", "gevangen", "vang", "d", "heeft", "de bal"),
    ("hangen", "hangt", "hing", "gehangen", "hang", "d", "heeft", "aan het klimrek"),
    ("dragen", "draagt", "droeg", "gedragen", "draag", "d", "heeft", "een zware tas"),
    ("stelen", "steelt", "stal", "gestolen", "steel", "d", "heeft", "een snoepje"),
    ("spreken", "spreekt", "sprak", "gesproken", "spreek", "t", "heeft", "met de juf"),
    ("glijden", "glijdt", "gleed", "gegleden", "glijd", "d", "is", "van de glijbaan"),
    ("fluiten", "fluit", "floot", "gefloten", "fluit", "t", "heeft", "op zijn fluitje"),
    ("knijpen", "knijpt", "kneep", "geknepen", "knijp", "t", "heeft", "in mijn arm"),
    ("schrikken", "schrikt", "schrok", "geschrokken", "schrik", "t", "is", "van de hond"),
    ("blazen", "blaast", "blies", "geblazen", "blaas", "d", "heeft", "op zijn toeter"),
    ("wijzen", "wijst", "wees", "gewezen", "wijs", "d", "heeft", "naar de maan"),
    ("snijden", "snijdt", "sneed", "gesneden", "snijd", "d", "heeft", "in zijn vinger"),
    ("liegen", "liegt", "loog", "gelogen", "lieg", "d", "heeft", "tegen mama"),
    ("duiken", "duikt", "dook", "gedoken", "duik", "t", "is", "in het water"),
    ("grijpen", "grijpt", "greep", "gegrepen", "grijp", "t", "heeft", "zijn knuffel"),
    ("kiezen", "kiest", "koos", "gekozen", "kies", "d", "heeft", "de rode"),
]

# Regular (weak) verbs: lemma, pres3, stem, voice, aux, complement.
REGULAR = [
    ("maken", "maakt", "maak", "t", "heeft", "een tekening"),
    ("spelen", "speelt", "speel", "d", "heeft", "met de blokken"),
    ("werken", "werkt", "werk", "t", "heeft", "in de tuin"),
    ("wonen", "woont", "woon", "d", "heeft", "in een klein huis"),
    ("leren", "leert", "leer", "d", "heeft", "een nieuw woord"),
    ("pakken", "pakt", "pak", "t", "heeft", "een rode bal"),
    ("praten", "praat", "praat", "t", "heeft", "met opa"),
    ("fietsen", "fietst", "fiets", "t", "is", "naar oma"),
    ("knippen", "knipt", "knip", "t", "heeft", "een plaatje"),
    ("plakken", "plakt", "plak", "t", "heeft", "een sticker op de deur"),
    ("bouwen", "bouwt", "bouw", "d", "heeft", "een toren"),
    ("huilen", "huilt", "huil", "d", "heeft", "heel hard"),
    ("dansen", "danst", "dans", "t", "heeft", "met mama"),
    ("poetsen", "poetst", "poets", "t", "heeft", "zijn tanden"),
    ("stoppen", "stopt", "stop", "t", "is", "met eten"),
    ("rennen", "rent", "ren", "d", "is", "naar de deur"),
    ("gooien", "gooit", "gooi", "d", "heeft", "de bal in de lucht"),
    ("kussen", "kust", "kus", "t", "heeft", "de baby"),
    ("schoppen", "schopt", "schop", "t", "heeft", "tegen de bal"),
    ("tekenen", "tekent", "teken", "d", "heeft", "een mooi huis"),
    ("wandelen", "wandelt", "wandel", "d", "heeft", "in het bos"),
    ("timmeren", "timmert", "timmer", "d", "heeft", "aan een kastje"),
    ("zetten", "zet", "zet", "t", "heeft", "de beker op tafel"),
    ("wachten", "wacht", "wacht", "t", "heeft", "op de bus"),
]

# Candidate novel verbs: real-but-rare verbs (kept only if absent from the
# training text, checked in make_items.py) and invented "wug" verbs.
# lemma, pres3, stem, voice, kind
NOVEL_CANDIDATES = [
    ("sjouwen", "sjouwt", "sjouw", "d", "rare_real"),
    ("dweilen", "dweilt", "dweil", "d", "rare_real"),
    ("harken", "harkt", "hark", "t", "rare_real"),
    ("breien", "breit", "brei", "d", "rare_real"),
    ("zeilen", "zeilt", "zeil", "d", "rare_real"),
    ("kneden", "kneedt", "kneed", "d", "rare_real"),
    ("boenen", "boent", "boen", "d", "rare_real"),
    ("stampen", "stampt", "stamp", "t", "rare_real"),
    ("blimpen", "blimpt", "blimp", "t", "nonce"),
    ("wuggen", "wugt", "wug", "d", "nonce"),
    ("klepen", "kleept", "kleep", "t", "nonce"),
    ("frokken", "frokt", "frok", "t", "nonce"),
    ("stuinen", "stuint", "stuin", "d", "nonce"),
    ("plaren", "plaart", "plaar", "d", "nonce"),
    ("dwelen", "dweelt", "dweel", "d", "nonce"),
    ("snaffen", "snaft", "snaf", "t", "nonce"),
    ("tjoeken", "tjoekt", "tjoek", "t", "nonce"),
    ("gromen", "groomt", "groom", "d", "nonce"),
    ("blijpen", "blijpt", "blijp", "t", "nonce"),
    ("kruiven", "kruift", "kruif", "d", "nonce"),
    ("trimpen", "trimpt", "trimp", "t", "nonce"),
    ("glokken", "glokt", "glok", "t", "nonce"),
    ("kwanen", "kwaant", "kwaan", "d", "nonce"),
    ("spoeren", "spoert", "spoer", "d", "nonce"),
    ("flenen", "fleent", "fleen", "d", "nonce"),
    ("zwappen", "zwapt", "zwap", "t", "nonce"),
    ("sprieken", "spriekt", "spriek", "t", "nonce"),
    ("brolen", "broolt", "brool", "d", "nonce"),
    ("plemmen", "plemt", "plem", "d", "nonce"),
    ("knoefen", "knoeft", "knoef", "t", "nonce"),
]

NOVEL_COMPLEMENT = "heel lang"
NOVEL_AUX = "heeft"


def weak_past(stem, voice):
    """Regular simple past singular: stem + te/de (loop -> loopte)."""
    return stem + ("te" if voice == "t" else "de")


def weak_participle(stem, voice):
    """Regular participle: ge + stem + t/d, without doubling a final t/d."""
    ending = "t" if voice == "t" else "d"
    if stem.endswith(ending):
        ending = ""
    body = stem
    if body.startswith("e"):
        # ge + eet -> geëet (diaeresis marks the syllable break)
        body = "ë" + body[1:]
    return "ge" + body + ending


def strong_participle_from_infinitive(lemma):
    """Strong-pattern participle without vowel change: ge + infinitive."""
    return "ge" + lemma


def irregular_rows():
    rows = []
    for lemma, pres3, past, ptc, stem, voice, aux, compl in IRREGULAR:
        rows.append({
            "lemma": lemma, "verb_class": "irregular", "present": pres3,
            "past": past, "participle": ptc, "stem": stem, "voice": voice,
            "aux": aux, "complement": compl,
            "past_error": weak_past(stem, voice),
            "participle_error": weak_participle(stem, voice),
        })
    return rows


def regular_rows():
    rows = []
    for lemma, pres3, stem, voice, aux, compl in REGULAR:
        rows.append({
            "lemma": lemma, "verb_class": "regular", "present": pres3,
            "past": weak_past(stem, voice), "participle": weak_participle(stem, voice),
            "stem": stem, "voice": voice, "aux": aux, "complement": compl,
            # Regular verbs have no overregularisation. Their contrast error is
            # the strong pattern ge + infinitive (gemaken), used only for participles.
            "past_error": "",
            "participle_error": strong_participle_from_infinitive(lemma),
        })
    return rows


def all_known_rows():
    return irregular_rows() + regular_rows()


def child_error_variants(row):
    """Spellings a child's weak form of an irregular verb could take.

    Returns {form: kind}. kind is "overregularised_past" (loopte, loopten),
    "overregularised_participle" (geloopt), or "hybrid" (weak ending on the
    irregular past stem: liepte, gekeekt; reported separately). Either voicing
    is allowed because transcribers write what they hear. The kind comes from
    how the form was built, never from its spelling (geef-de is a past).
    """
    stem, past = row["stem"], row["past"]
    variants = {}
    for voice in ["t", "d"]:
        variants[weak_past(stem, voice)] = "overregularised_past"
        variants[weak_past(stem, voice) + "n"] = "overregularised_past"
        variants[weak_participle(stem, voice)] = "overregularised_participle"
        if stem.startswith("e"):
            variants["ge" + stem + ("" if stem.endswith(voice) else voice)] = "overregularised_participle"
    if not past.endswith(("t", "d")):
        for voice in ["t", "d"]:
            variants.setdefault(weak_past(past, voice), "hybrid")
            variants.setdefault("ge" + past + voice, "hybrid")
    for real in {row["present"], row["past"], row["participle"], row["lemma"]}:
        variants.pop(real, None)
    return variants


# Irregular past plurals (not derivable by rule: las -> lazen, gaf -> gaven).
PAST_PLURAL = {
    "lopen": "liepen", "slapen": "sliepen", "eten": "aten", "drinken": "dronken",
    "zingen": "zongen", "springen": "sprongen", "vallen": "vielen", "komen": "kwamen",
    "kijken": "keken", "lezen": "lazen", "geven": "gaven", "nemen": "namen",
    "liggen": "lagen", "vliegen": "vlogen", "zwemmen": "zwommen", "rijden": "reden",
    "blijven": "bleven", "kruipen": "kropen", "bijten": "beten", "breken": "braken",
    "schrijven": "schreven", "vinden": "vonden", "helpen": "hielpen", "roepen": "riepen",
    "schieten": "schoten", "trekken": "trokken", "sluiten": "sloten", "krijgen": "kregen",
    "brengen": "brachten", "denken": "dachten", "kopen": "kochten", "zoeken": "zochten",
    "weten": "wisten", "vangen": "vingen", "hangen": "hingen", "dragen": "droegen",
    "stelen": "stalen", "spreken": "spraken", "glijden": "gleden", "fluiten": "floten",
    "knijpen": "knepen", "schrikken": "schrokken", "blazen": "bliezen", "wijzen": "wezen",
    "snijden": "sneden", "liegen": "logen", "duiken": "doken", "grijpen": "grepen",
    "kiezen": "kozen",
}

# Past forms that are also frequent non-verb words in child/adult speech
# (op schoot, een sloot, een beet, de greep, de stal, wees lief!, de reden,
# de namen, dronken, lagen, gaven, stalen). They are excluded from corpus
# COUNTS only; the model probes are unaffected because they score forms in
# an unambiguous verbal context.
AMBIGUOUS_PAST_FORMS = {"schoot", "sloot", "beet", "greep", "stal", "wees",
                        "reden", "wezen", "namen", "dronken", "lagen", "gaven",
                        "stalen", "sloten", "schoten", "grepen", "beten"}


def past_forms_for_counting(row):
    """Unambiguous simple-past spellings (singular and plural) for corpus counts."""
    if row["verb_class"] == "regular":
        forms = {row["past"], row["past"] + "n"}
    else:
        forms = {row["past"], PAST_PLURAL[row["lemma"]]}
    return sorted(forms - AMBIGUOUS_PAST_FORMS)
