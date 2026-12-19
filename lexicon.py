"""Small linguistic lexicons used by the rule-based corrector and the error classifier.

These lists are deliberately compact and hand-written so that the whole pipeline
(detection -> classification -> explanation) is transparent and explainable in the
report. They are NOT a full morphological analyser; see "Limitations" in the README.
"""

DETERMINERS = {
    "a", "an", "the", "this", "that", "these", "those", "some", "any", "each",
    "every", "no", "much", "many", "few", "little", "another", "other", "both",
    "all", "either", "neither", "several",
}

PREPOSITIONS = {
    "in", "on", "at", "to", "for", "of", "with", "by", "from", "about", "into",
    "onto", "over", "under", "through", "during", "before", "after", "between",
    "among", "against", "towards", "toward", "upon", "within", "without",
    "across", "along", "around", "behind", "beyond", "near", "since", "until", "till",
}

PRONOUNS = {
    "i", "me", "my", "mine", "myself", "you", "your", "yours", "yourself",
    "he", "him", "his", "himself", "she", "her", "hers", "herself",
    "it", "its", "itself", "we", "us", "our", "ours", "ourselves",
    "they", "them", "their", "theirs", "themselves", "who", "whom", "whose",
}

SUBJECT_PRONOUNS = {"i", "you", "he", "she", "it", "we", "they"}

NUMBER_WORDS = {
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "twenty", "thirty", "hundred", "thousand",
}

# lemma -> (simple past, past participle). "be" is handled separately.
IRREGULAR_VERBS = {
    "have": ("had", "had"), "do": ("did", "done"), "go": ("went", "gone"),
    "see": ("saw", "seen"), "eat": ("ate", "eaten"), "take": ("took", "taken"),
    "give": ("gave", "given"), "write": ("wrote", "written"),
    "speak": ("spoke", "spoken"), "break": ("broke", "broken"),
    "choose": ("chose", "chosen"), "drive": ("drove", "driven"),
    "know": ("knew", "known"), "grow": ("grew", "grown"),
    "throw": ("threw", "thrown"), "fly": ("flew", "flown"),
    "wear": ("wore", "worn"), "draw": ("drew", "drawn"),
    "begin": ("began", "begun"), "come": ("came", "come"), "run": ("ran", "run"),
    "buy": ("bought", "bought"), "bring": ("brought", "brought"),
    "think": ("thought", "thought"), "teach": ("taught", "taught"),
    "catch": ("caught", "caught"), "find": ("found", "found"),
    "get": ("got", "got"), "make": ("made", "made"), "say": ("said", "said"),
    "tell": ("told", "told"), "sell": ("sold", "sold"), "send": ("sent", "sent"),
    "build": ("built", "built"), "leave": ("left", "left"), "meet": ("met", "met"),
    "keep": ("kept", "kept"), "sit": ("sat", "sat"), "stand": ("stood", "stood"),
    "win": ("won", "won"), "lose": ("lost", "lost"), "pay": ("paid", "paid"),
    "read": ("read", "read"), "forget": ("forgot", "forgotten"),
    "swim": ("swam", "swum"), "sing": ("sang", "sung"),
    "drink": ("drank", "drunk"), "fall": ("fell", "fallen"),
    "hold": ("held", "held"), "hear": ("heard", "heard"),
    "understand": ("understood", "understood"), "sleep": ("slept", "slept"),
    "feel": ("felt", "felt"), "put": ("put", "put"), "cut": ("cut", "cut"),
    "set": ("set", "set"), "let": ("let", "let"), "hit": ("hit", "hit"),
    "rise": ("rose", "risen"), "ride": ("rode", "ridden"),
    "hide": ("hid", "hidden"), "steal": ("stole", "stolen"),
    "wake": ("woke", "woken"), "lead": ("led", "led"),
    "spend": ("spent", "spent"), "lend": ("lent", "lent"),
    "become": ("became", "become"), "show": ("showed", "shown"),
}

# Common regular verbs (base form). Used to tell verbs from nouns and to find lemmas.
REGULAR_VERBS = set("""
walk play work like want need study live use complete submit enjoy help watch
talk call ask answer open close start stop finish learn love hate try cook clean
wash jump laugh listen look move turn wait visit travel carry visit create
discuss explain bark arrive stay happen change decide agree believe belong
borrow cry dance decorate deliver describe design develop expect fix follow
improve include invite join kill kiss knock mention miss need notice offer
order paint plan pick pull push reach remember repeat reply rest return save
share shout smile smell snow stir suggest surprise test thank touch train
trust wish worry rain
""".split())

BE_FORMS = {"am", "is", "are", "was", "were", "be", "been", "being"}
MODALS = {"will", "would", "shall", "should", "can", "could", "may", "might", "must"}

IRREGULAR_PLURALS = {
    "child": "children", "man": "men", "woman": "women", "person": "people",
    "foot": "feet", "tooth": "teeth", "mouse": "mice", "goose": "geese",
}

# Singular nouns the rule-based plural fixer knows about (after a plural quantifier).
COMMON_NOUNS = set("""
book student child man woman person friend brother sister teacher day week month year
car house boy girl dog cat apple pen question answer problem idea city country
""".split())

UNCOUNTABLE_NOUNS = {
    "information", "advice", "furniture", "homework", "knowledge", "equipment",
    "luggage", "news", "research", "traffic", "weather", "music", "money",
}

# Words whose first *sound* decides a/an, overriding the first-letter rule.
A_BEFORE_VOWEL_LETTER = ("uni", "use", "usu", "uti", "eu", "one", "once", "ubi", "uro", "uk")
UNI_EXCEPTIONS = ("unin", "unim", "unid", "unap", "unab", "unac")
AN_BEFORE_CONSONANT_LETTER = ("hour", "honest", "honor", "honour", "heir")

PAST_TIME_MARKERS = (
    r"yesterday|\bago\b|last\s+(?:night|week|month|year|weekend|summer|winter|monday|"
    r"tuesday|wednesday|thursday|friday|saturday|sunday)|in\s+(?:19|20)\d\d|just now"
)

# Fixed prepositional collocations: (regex, replacement). Case of the first letter is kept.
PREP_COLLOCATIONS = [
    (r"\binterested\s+on\b", "interested in"),
    (r"\b(discuss(?:ed|es|ing)?)\s+about\b", r"\1"),
    (r"\b(mention(?:ed|s|ing)?)\s+about\b", r"\1"),
    (r"\b(emphasi[sz](?:e|ed|es|ing))\s+on\b", r"\1"),
    (r"\b(depend(?:s|ed|ing)?)\s+of\b", r"\1 on"),
    (r"\bmarried\s+with\b", "married to"),
    (r"\bproud\s+for\b", "proud of"),
    (r"\bafraid\s+from\b", "afraid of"),
    (r"\baware\s+about\b", "aware of"),
    (r"\bcapable\s+to\b", "capable of"),
    (r"\b(contribut(?:e|ed|es|ing))\s+on\b", r"\1 to"),
    (r"\b(participat(?:e|ed|es|ing))\s+to\b", r"\1 in"),
    (r"\b(comprise[sd]?)\s+of\b", r"\1"),
]
