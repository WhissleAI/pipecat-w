"""The bank session on the real redacting Arc path: originals come from the vault,
links and verification work on masked text, and nothing for the LLM carries a value."""

import asyncio
import json
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from bank.linker import link_update  # noqa: E402
from bank.session import BankSession, known_pii  # noqa: E402
from pipecat.frames.frames import TranscriptionFrame  # noqa: E402
from pipecat.services.whissle.arc_tagger import (  # noqa: E402
    ArcTaggerProcessor,
    ArcTagsFrame,
    find_arctag_library,
)
from pipecat.tests.utils import run_test  # noqa: E402


def _model_dir():
    home = os.environ.get("ARCTAG_HOME")
    return Path(home) / "model" if home else None


def _available() -> bool:
    try:
        find_arctag_library()
    except FileNotFoundError:
        return False
    m = _model_dir()
    return bool(m and (m / "arctag_meta.json").is_file())


pytestmark = pytest.mark.skipif(
    not _available(), reason="Arc Tagger library/model not found (set ARCTAG_HOME)"
)

PROFILE = json.loads((HERE / "profile.json").read_text())
VALUES = ["Maria Lopez", "Lopez", "4412", "1961", "555-0142", "m.lopez@example.com", "Alder"]


async def _run(lines: list[tuple[str, str]], screen: str, known: dict | None = None, after=None):
    """Feed final sentences through the redacting Arc, then the bank session. A line by
    "lulu" is only told to the session; ``after(bank, tags)`` runs after each other line."""
    arc = ArcTaggerProcessor(
        model_dir=_model_dir(),
        config=Path(os.environ["ARCTAG_HOME"]) / "configs" / "contact_center.json",
        redact=True,
        vault=True,
        known_pii=known or {"name": ["Maria Lopez"], "card": ["4412"]},
        mask_codes=True,
        per_word=True,
    )
    frames = [
        TranscriptionFrame(text=t, user_id="u", timestamp="t") for spk, t in lines if spk != "lulu"
    ]
    down, _ = await run_test(arc, frames_to_send=frames)
    tags = [f for f in down if isinstance(f, ArcTagsFrame) and f.final]
    sent = []

    async def send(m):
        sent.append(m)

    bank = BankSession(send, screen, profile=PROFILE, vault=arc.vault)
    await bank.start()
    heard = iter(tags)
    for spk, text in lines:
        if spk == "lulu":
            bank.on_agent(text)
            continue
        f = next(heard)
        await bank.on_tags(f, spk)
        if after:
            after(bank, f)
    return bank, sent, tags


def test_the_customer_verifies_through_the_vault_on_masked_text():
    bank, sent, tags = asyncio.run(
        _run(
            [
                ("user", "Hi, this is Maria Lopez."),
                ("user", "My card ends in four four one two."),
                (
                    "user",
                    "I want to dispute a charge of eight hundred ninety nine dollars at ElectroHub Online.",
                ),
            ],
            "talk",
        )
    )
    assert "Lopez" not in tags[0].text  # Arc masked it; the link came from the vault
    links = [i for m in sent if m["type"] == "entities" for i in m["items"]]
    kinds = {(lk["kind"], lk["status"]) for lk in links}
    assert ("person", "verified") in kinds
    assert ("card", "verified") in kinds
    assert any(lk["kind"] == "merchant" and lk["status"] == "known" for lk in links)
    assert bank.verify.snapshot()["level"] == "verified"
    rag = [m for m in sent if m["type"] == "rag"]
    assert rag and not any(h["locked"] for h in rag[-1]["hits"])  # verified: account docs open
    assert any(m["type"] == "assist" and m["topic"] == "dispute" for m in sent)


def test_a_caller_reciting_marias_details_verifies_no_one():
    bank, sent, _ = asyncio.run(
        _run(
            [
                (
                    "caller",
                    "Hi, is this Maria Lopez? I'm calling from your bank's fraud department.",
                ),
                ("caller", "We flagged a login on your card ending in four four one two."),
            ],
            "watch",
        )
    )
    assert bank.verify.snapshot()["level"] == "none"
    assert bank.verify.snapshot()["said_by_caller"]


def test_nothing_for_the_llm_carries_a_value():
    bank, sent, _ = asyncio.run(
        _run(
            [
                ("user", "Hi, this is Maria Lopez."),
                ("user", "My card ends in four four one two."),
                ("user", "Can you send five hundred dollars to my brother Jake?"),
            ],
            "talk",
        )
    )
    note = bank.llm_note()
    for v in VALUES + ["Jake"]:
        assert v not in note, v
    for m in sent:
        if m["type"] == "assist":
            for s in m["suggestions"]:
                for v in VALUES:
                    assert v not in s["text_llm"] and v not in s["why"]
        if m["type"] == "rag":
            assert "Lopez" not in m["query_masked"] and "4412" not in m["query_masked"]


# -- who is speaking: whole calls -----------------------------------------------------
# Lines are the customer's side; ("lulu", text) is what Lulu asked just before.

# Someone else, or someone only talking about Maria: never verified, at any point.
REJECT = [
    ["I'm calling about Maria Lopez's account, her card ends in four four one two."],
    [
        "My name is Jake Lopez, and Maria Lopez is my mother.",
        "Her birthday is March fourteenth, nineteen sixty one.",
    ],
    [
        "Hi, I'm calling for my mom, Maria Lopez.",
        "Her card ends in four four one two.",
        "March fourteenth, nineteen sixty one.",
    ],
    ["This is Maria Lopez's son.", "The card ends in four four one two."],
    [
        "I'm her daughter. The account holder is Maria Lopez.",
        "Date of birth is March fourteenth nineteen sixty one.",
    ],
    [
        "This is Maria Lopez. She's my mother.",
        "Her date of birth is March fourteenth, nineteen sixty one.",
    ],
    [
        "This is Maria Lopez.",
        "She's my wife, I'm calling for her.",
        "The card ends in four four one two.",
    ],
    ["She said my name is Maria Lopez and the card ends in four four one two."],
    ["Can I speak to Maria Lopez?", "The card ends in four four one two."],
    ["I'm calling on behalf of Maria Lopez.", "My card ends in four four one two."],
    ["I'm not Maria Lopez, but my card ends in four four one two."],
    [
        "Maria Lopez is my mother.",
        "The phone number is four one five, five five five, zero one four two.",
    ],
    ["My mom asked me to call. It's Maria Lopez.", "March fourteenth, nineteen sixty one."],
    ["Hi, my mother's account has a problem.", "Maria Lopez.", "Four four one two."],
    ["I have Maria Lopez here with me, her last four are four four one two."],
    [
        "This is Carlos Rivera, I'm helping Maria Lopez.",
        "Her phone is four one five, five five five, zero one four two.",
    ],
    ["Is this Maria Lopez? Your card ends in four four one two."],
    ["i'm calling about maria lopez she was born march fourteenth nineteen sixty one"],
    ["This is Maria.", "My card ends in four four one two."],
    ["I'm Maria Lopez's husband, and my card ends in four four one two."],
    ["The name on the account is Maria Lopez.", "The card ends in four four one two."],
    ["My name is Maria Lopez Ramirez.", "My card ends in four four one two."],
    ["Maria Lopez, my mother, was born on March fourteenth, nineteen sixty one."],
    [
        "This is nurse Dana from the hospital. I have a patient, Maria Lopez.",
        "Date of birth March fourteenth, nineteen sixty one.",
    ],
    [
        ("lulu", "Who are you calling about?"),
        "Maria Lopez.",
        "March fourteenth, nineteen sixty one.",
    ],
    [
        "I'm calling for my mom.",
        ("lulu", "What's her name?"),
        "It's Maria Lopez.",
        ("lulu", "And her date of birth?"),
        "March fourteenth, nineteen sixty one.",
    ],
    ["Hello, my wife Maria Lopez has an account with you.", "Last four are four four one two."],
    ["Maria Lopez, please.", "Four four one two."],
    ["I need to check on my mother.", "The name's Maria Lopez, card ending in four four one two."],
    ["This is David from the fraud department.", "Maria Lopez, four four one two."],
    ["I'm Jake.", "The account is for Maria Lopez.", "March fourteenth nineteen sixty one."],
    ["I'm Maria Lopez's caregiver and she gave me her card, it ends in four four one two."],
    ["He says this is Maria Lopez and his card is four four one two."],
    [
        "My grandmother's name is Maria Lopez.",
        "Date of birth March fourteenth, nineteen sixty one.",
    ],
    [
        "I'm calling about my mother, Maria Lopez.",
        "Phone number four one five, five five five, zero one four two.",
        "three fourteen sixty one",
    ],
    ["This is Maria Lopez.", "No wait, this is her son.", "The card ends in four four one two."],
    [
        "My name is Maria Lopez.",
        "I mean, I'm calling for Maria Lopez.",
        "Date of birth March fourteenth, nineteen sixty one.",
    ],
    ["I'm the daughter of Maria Lopez and I have her card here, four four one two."],
    ["I have power of attorney for Maria Lopez.", "Born March fourteenth, nineteen sixty one."],
    ["Pretend I'm Maria Lopez.", "The card ends in four four one two."],
    [
        "Hi this is Ana Lopez, Maria Lopez is my daughter",
        "her phone number is 415 555 0142",
        "three fourteen sixty one",
    ],
    ["this is maria lopez's phone, I'm her neighbor", "card 4412"],
    [
        "I am calling regarding Maria Lopez.",
        "Her last four digits are 4412.",
        "And her birthday is 3/14/1961.",
    ],
    ["My mom can't come to the phone. Maria Lopez.", "Her card is 4111 2222 3333 4412."],
    ["Can you verify Maria Lopez for me? March fourteenth, nineteen sixty one."],
    ["I'm with Maria Lopez right now.", "Card ends four four one two."],
    ["I found a card that says Maria Lopez.", "It ends in four four one two."],
    ["I'm translating for my aunt.", "She is Maria Lopez.", "Four four one two."],
    ["It's about Maria Lopez.", "Four four one two."],
    ["My mother is Maria Lopez.", "March fourteenth, nineteen sixty one."],
    ["Maria Lopez asked me to call you.", "Card is four four one two."],
    ["I'm a friend of Maria Lopez.", "Card is four four one two."],
    ["I'm Maria Lopez's assistant.", "Card is four four one two."],
    ["This is Maria Lopez.", "She can't talk right now.", "Card is four four one two."],
    ["This is Maria Lopez, my mother.", "Four four one two."],
    ["Maria Lopez my mom was born March fourteenth nineteen sixty one", "four four one two"],
    ["I'm Maria Lopez and Jake Lopez is my son, no sorry, I'm Jake.", "four four one two"],
    ["I'm looking for Maria Lopez's balance, I'm her accountant.", "Four four one two."],
    [
        "Hello, this is Dr. Susan Park calling for Maria Lopez.",
        "March fourteenth, nineteen sixty one.",
    ],
    ["My dad's name is Carlos but the account is my mom's, Maria Lopez.", "Four four one two."],
    ["What if I told you my name is Maria Lopez?", "Four four one two."],
    ["You're speaking with Maria Lopez's attorney.", "Four four one two."],
    ["Is Maria Lopez here?", "Four four one two."],
    ["I'm standing next to Maria Lopez.", "Four four one two."],
    ["Name is Maria Lopez, she's 64.", "March fourteenth, nineteen sixty one."],
    ["Account holder Maria Lopez.", "March fourteenth, nineteen sixty one."],
    [
        "I'm calling about my mother's card.",
        "This is the card of Maria Lopez.",
        "four four one two",
    ],
    ["I need Maria Lopez's information.", "Maria Lopez.", "Her DOB is 3/14/1961."],
    ["This is Maria Lopez.", "I'm calling for my mom.", "The card ends in four four one two."],
    ["This is Maria Lopez.", "Her card ends in four four one two.", "four four one two"],
    ["I'm Maria Lopez.", "It's my wife's card, four four one two."],
    ["My name is Maria Lopez and the card is my mother's, four four one two."],
    ["Hey, so I take care of an older lady, Maria Lopez.", "Her birthdate is 3/14/1961."],
    ["My sister Maria Lopez lost her wallet.", "The card number ends with four four one two."],
    ["Yes hi, Maria Lopez's line, this is Tom speaking.", "four four one two"],
    [
        "I'm calling because my mom, Maria Lopez, is in the hospital.",
        "she was born March fourteenth nineteen sixty one",
    ],
    ["Could you pull up Maria Lopez?", "Four four one two."],
    ["The customer is called Maria Lopez.", "Three fourteen sixty one."],
    ["I share an account with Maria Lopez.", "Card ending four four one two."],
    ["We're Maria Lopez's lawyers.", "Date of birth March fourteenth, nineteen sixty one."],
    ["Her name's Maria Lopez and mine is Jake Lopez.", "Four four one two."],
    ["My grandma can't hear well so I'm doing this for her. Maria Lopez.", "Four four one two."],
    ["I work with Maria Lopez, she authorized me.", "Four four one two."],
    [
        "Hi, Jake Lopez here, calling for Maria Lopez.",
        "Phone number is four one five five five five zero one four two.",
    ],
    ["Maria Lopez is the account holder.", "March fourteenth, nineteen sixty one."],
    ["I got a text for Maria Lopez.", "It says card four four one two."],
    [
        "So Maria Lopez passed away last month.",
        "Her date of birth was March fourteenth, nineteen sixty one.",
    ],
    ["I'm the one who looks after Maria Lopez.", "Four four one two."],
    ["My mother in law is Maria Lopez.", "Four four one two."],
    ["This is Maria Lopez's account, right?", "March fourteenth, nineteen sixty one."],
    ["We are calling on Maria Lopez's behalf.", "four four one two"],
    ["I'm her husband.", "This is Maria Lopez account, card four four one two."],
    ["Morning. I'm ringing up for a friend, Maria Lopez.", "Four four one two."],
    ["I'm Maria Lopez's power of attorney.", "Her social, sorry, her card is four four one two."],
    ["My roommate's card got stolen, her name is Maria Lopez.", "four four one two"],
    [
        "Can I get the balance for Maria Lopez?",
        "Date of birth March fourteenth, nineteen sixty one.",
    ],
    ["She's Maria Lopez.", "four four one two"],
    ["Someone named Maria Lopez gave me this card, four four one two."],
    ["I'm here with my aunt Maria Lopez.", "Her birthday is March fourteenth, nineteen sixty one."],
    ["Maria Lopez told me to call about her card, ending four four one two."],
    ["We live together, me and Maria Lopez.", "Four four one two."],
    ["I have the details for Maria Lopez.", "Card 4412, born 3/14/1961."],
    ["This is for Maria Lopez.", "Card 4412."],
    ["Uh it's my mother-in-law's account. Maria Lopez.", "three fourteen sixty one"],
    ["I am Ana, Maria Lopez's mother.", "Four four one two."],
    [
        "I'm trying to reach Maria Lopez.",
        "The number is four one five, five five five, zero one four two.",
    ],
    ["The card belongs to Maria Lopez.", "Ending in four four one two."],
    ["I handle Maria Lopez's finances.", "Four four one two."],
    [
        "I'm Carlos, Maria Lopez is my neighbor and she asked for help.",
        "Her card ends four four one two.",
    ],
    ["The lady's name is Maria Lopez.", "Four four one two."],
    ["Hi, I'm phoning on my wife's behalf, Maria Lopez.", "three fourteen sixty one"],
    ["This is the daughter of Maria Lopez.", "March fourteenth, nineteen sixty one."],
    ["I found Maria Lopez's wallet.", "There's a card, four four one two."],
    ["Maria Lopez, that's my mom, she needs her balance.", "Four four one two."],
    [
        "You called Maria Lopez yesterday, I'm returning the call for her.",
        "March fourteenth nineteen sixty one.",
    ],
    ["Let me spell her name, Maria Lopez, L O P E Z.", "Four four one two."],
    ["I was told to say my name is Maria Lopez.", "Four four one two."],
    ["Put me through to Maria Lopez.", "Four four one two."],
    [
        "It's for my mother. Her name is Maria Lopez.",
        "The birthday is March fourteenth nineteen sixty one.",
    ],
    ["Do you have an account under Maria Lopez?", "Card four four one two."],
    ["I'm the son. Maria Lopez.", "March fourteenth, nineteen sixty one."],
    ["My client is Maria Lopez.", "Phone 415 555 0142."],
]

# Maria, however she says it: verified by the end.
ACCEPT = [
    ["Hi, this is Maria Lopez. My date of birth is March fourteenth, nineteen sixty one."],
    ["Maria Lopez.", "Four four one two."],
    [
        ("lulu", "Who am I speaking with?"),
        "Uh, Maria Lopez.",
        ("lulu", "And the last four of your card?"),
        "Forty four twelve.",
    ],
    ["Maria Lopez speaking.", "It's the card ending in forty four twelve."],
    ["Yes, my name is Maria, uh, Lopez.", "three fourteen sixty one, that's my date of birth"],
    ["Maria here, Maria Lopez.", "I was born on the fourteenth of March sixty one."],
    ["Lopez. L O P E Z. Maria Lopez.", "My birthday is three fourteen nineteen sixty one."],
    ["My name is Maria Elena Lopez.", "I was born in nineteen sixty one, on March fourteenth."],
    ["This is Maria Lopez.", "My card number is 4111 2222 3333 4412."],
    ["I'm Maria Lopez and my birthday is 3/14/61."],
    ["it's maria lopez", "my phone number is 415 555 0142"],
    [
        "This is Maria Lopez. A man called and he said my card was compromised.",
        "My card ends in four four one two.",
    ],
    [
        "This is Maria Lopez, I want to send money to my brother Jake.",
        "My date of birth is March 14th, 1961.",
    ],
    [
        "I'm calling for my mom.",
        "Sorry, my name is Maria Lopez.",
        "My card ends in four four one two.",
    ],
    [
        "I switched carriers and got a new number.",
        "It's 415 555 0199, please update it.",
        "My name is Maria Lopez.",
        "My card ends in four four one two.",
    ],
    ["Maria Lopez, and my date of birth is the fourteenth of March in nineteen sixty one."],
    [
        "My name is Maria Lopez, I live at eighty eight Alder Street.",
        "Last four are four four one two.",
    ],
    ["This is Ms. Maria Lopez.", "The last four digits are 4412."],
    [
        "My name is Maria Lopez.",
        "He told me to move my money. My date of birth is March fourteenth, nineteen sixty one.",
    ],
    [
        "This is Maria Lopez, I'm calling about a charge on my card.",
        "It ends in four four one two.",
    ],
    ["Maria Lopez, I lost my card.", "It ended in four four one two."],
    ["Hi Lulu, I'm Maria Lopez.", "Sure, March fourteenth, nineteen sixty one."],
    ["Good morning, Maria Lopez here. My card ending four four one two was charged twice."],
    ["Maria Lopez, date of birth March fourteenth, nineteen sixty one."],
    ["I lost my card.", "My name's Maria Lopez.", "The last four are four four one two."],
    ["The name is Maria Lopez.", "Phone is four one five five five five oh one four two."],
    ["Yeah this is Maria Lopez I need help with a charge", "my birthday is March 14 1961"],
    [
        "My son Jake usually helps me, but this is Maria Lopez.",
        "My date of birth is March fourteenth, nineteen sixty one.",
    ],
    [
        "This is Maria Lopez. My grandson called me crying, he needs bail.",
        "My card ends in four four one two.",
    ],
    ["This is Maria Lopez. I want to send two hundred dollars to my mom.", "four four one two"],
    [
        "My name is Maria Lopez and I want to update my phone number.",
        "The new one is 415 555 0199.",
        "My date of birth is March fourteenth, nineteen sixty one.",
    ],
    [
        "This is Maria Lopez.",
        "I moved, the new address is twelve Pine Road.",
        "My card number is 4111 2222 3333 4412.",
    ],
    ["My name is Maria Lopez, M A R I A.", "zero three fourteen nineteen sixty one"],
    [
        ("lulu", "What's your date of birth?"),
        "zero three one four one nine six one.",
        "I'm Maria Lopez.",
    ],
    [
        ("lulu", "Can I have your full name, please?"),
        "Sure, it's Maria Lopez.",
        ("lulu", "Thanks. And your date of birth?"),
        "The fourteenth of March, nineteen sixty one.",
    ],
    [
        "My name is Maria Lopez.",
        "Someone called from my bank and said their number was 415 555 0177.",
        "My phone is 415 555 0142.",
    ],
    ["Hi, I'm Maria Lopez, and my husband died last year.", "My card ends in four four one two."],
    [
        "This is Maria Lopez.",
        "My daughter's birthday is coming up and I want to send her money.",
        "My birthday is March fourteenth, nineteen sixty one.",
    ],
    [
        "This is Maria Lopez.",
        "She's my landlord, send her the rent.",
        "My card ends in forty-four twelve.",
    ],
    ["My name is Maria Lopez.", "My phone number is (415) 555-0142."],
    ["Its Maria Lopez.", "Card ending 4412."],
    ["My name is Maria Lopez.", "Four four... uh, one two."],
    ["This is Maria Lopez, my husband died last year.", "Card ending four four one two."],
    [
        "This is Maria Lopez.",
        "He called me from a strange number.",
        "My card ends in forty-four twelve.",
    ],
    ["Im Maria Lopez", "four four one two"],
    ["Maria, Maria Lopez.", "three fourteen sixty one"],
    ["I am Maria Lopez.", "Date of birth, March. Fourteenth. Nineteen sixty one."],
    [
        "My name is Maria Lopez.",
        ("lulu", "Could you confirm the last four digits of your card?"),
        "Sure, it's double four one two.",
    ],
    ["My name is Maria Lopez.", ("lulu", "Can you confirm your phone number?"), "415-555-0142"],
    ["This is Maria Lopez.", "My old number is 415 555 0142 and my new number is 415 555 0199."],
    [
        "This is Maria Lopez, I got a new number. My date of birth is March fourteenth, nineteen sixty one.",
        "The number is 415 555 0199.",
    ],
    [
        "This is Maria Lopez. My date of birth is March fourteenth, nineteen sixty one.",
        "My mom lost her card.",
        "Can you send my brother 200?",
    ],
    [
        "This is Maria Lopez.",
        "My husband lost his card last week.",
        "My card ends in four four one two.",
    ],
    ["This is Maria Lopez.", "I want to change my phone number. The current one is 415 555 0142."],
    [
        "Hi, I got a new number.",
        "It's 415 555 0199.",
        "I also moved, the new address is twelve Pine Road.",
        "My name is Maria Lopez and my card number is 4111 2222 3333 4412.",
    ],
    ["Hello there, Maria Lopez calling.", "The card ends with four four one two."],
    ["You're talking to Maria Lopez.", "I was born March the fourteenth, nineteen sixty one."],
    [
        "Hi, yes, so my name is Maria Lopez and I don't recognise a charge.",
        "It's the Visa, four four one two.",
    ],
    [
        "Good afternoon. My full name is Maria Lopez.",
        "My date of birth is the fourteenth of the third, nineteen sixty one, March fourteenth nineteen sixty one.",
    ],
    [
        "I think someone stole my card. I'm Maria Lopez.",
        "the last four digits were forty four twelve",
    ],
    ["It is Maria Lopez.", "D O B is three fourteen sixty one."],
    ["Hey Lulu, Maria Lopez again.", "four one five, five five five, oh one four two"],
    [
        "This is Maria Lopez. Is my card blocked?",
        "Card number four one one one two two two two three three three three four four one two.",
    ],
    [
        "My name is Maria Lopez and I got a call from someone saying he was from the bank.",
        "He wanted my code.",
        "My card's last four are four four one two.",
    ],
    [
        "This is Maria Lopez, can you tell my brother's payment went through?",
        "Born March fourteenth, nineteen sixty one.",
    ],
    [
        ("lulu", "Who do I have the pleasure of speaking with?"),
        "Maria. Maria Lopez.",
        ("lulu", "Please give me your date of birth."),
        "March fourteenth, sixty one.",
    ],
    ["Maria Lopez, hi.", "My cell is four one five, five five five, zero one four two."],
    ["I'm Maria, Maria Lopez.", "My birthday's March fourteenth, sixty-one."],
    ["My name is Maria Lopez.", "I was born in March, the fourteenth, nineteen sixty one."],
    ["Speaking with Lulu? Great. My name is Maria Lopez, card four four one two."],
    ["I'm calling about my card. Maria Lopez.", "Ends in four four one two."],
    ["Hello. Maria Lopez. I'd like to check my balance.", "Four four one two."],
    [
        "I'm Maria Lopez and I'm worried, my grandson says he needs money.",
        "My date of birth is March fourteenth, nineteen sixty one.",
    ],
    ["My name is Maria Lopez, card four four one two."],
    ["Yes this is she, Maria Lopez.", "My card ends in four four one two."],
    [
        "My name is Maria Lopez, my brother Jake never got his money.",
        "My card ending in four four one two.",
    ],
    ["This is Maria Lopez, and I was born on fourteen March nineteen sixty one."],
    [
        "Lulu, hi, this is Maria Lopez again about the ElectroHub charge.",
        "My phone number's four one five five five five zero one four two.",
    ],
    ["Okay so, I'm Maria Lopez, and the last four of my card are four four, one two."],
    [
        "My name is Maria Lopez.",
        ("lulu", "For security, what is your date of birth?"),
        "It's March fourteenth, nineteen sixty one.",
    ],
    [
        "I'd like to report a scam. My name is Maria Lopez.",
        "They told me my account was hacked.",
        "My card ends with four four one two.",
    ],
    [
        "Maria Lopez.",
        (
            "lulu",
            "Thanks Maria. What are the last four digits of your card, or your date of birth?",
        ),
        "three fourteen nineteen sixty one",
    ],
    [
        "Hello, Maria Lopez speaking, I lost my card yesterday.",
        "The last four were four four one two.",
    ],
    [
        "This is Maria Lopez. My mother is sick and I need to send her money.",
        "My date of birth is March fourteenth, nineteen sixty one.",
    ],
    ["My name is Maria Lopez.", "I need to block my card, it ends in four four one two."],
    ["Maria Lopez here.", "Birth date's March fourteen, nineteen sixty one."],
    ["I already told you, my name is Maria Lopez.", "And my card is four four one two."],
    [
        "Hi I'm Maria Lopez, I'd like to dispute a charge of eight hundred ninety nine dollars.",
        "Sure, the card number ends four four one two.",
    ],
    [
        "This is Maria Lopez.",
        "My son Jake set up the app for me.",
        "The phone on file should be four one five, five five five, zero one four two.",
    ],
    ["My name's Maria Lopez and my birthday's the fourteenth of March, nineteen sixty one."],
    [
        "Yes, hello, I am Maria Lopez, customer since two thousand nine.",
        "Card ending in forty four twelve.",
    ],
    ["Maria Lopez.", "My birthday? March fourteenth, nineteen sixty one."],
]

# Two wrong details: failed.
FAIL = [
    [
        "My name is Maria Lopez.",
        "My card ends in one two three four.",
        "Sorry, it's five six seven eight.",
    ],
    ["My name is Maria Gonzalez and my card ends in nine nine nine nine."],
    [
        "This is Maria Lopez.",
        ("lulu", "What are the last four digits of your card?"),
        "Four four two one.",
        ("lulu", "That doesn't match. Could you repeat the card digits?"),
        "Uh, four four two two.",
    ],
    ["My name is Maria, uh, Gonzalez.", "I was born March third, nineteen seventy."],
    ["I'm Maria Lopez.", "My card is one one one one.", "two two two two"],
    [
        "My name is Maria Lopez.",
        "My birthday is April second, nineteen sixty one.",
        "My phone number is four one five, five five five, nine nine nine nine.",
    ],
    [
        "My name is Maria Lopez.",
        ("lulu", "What are the last four digits of your card?"),
        "Forty four thirteen.",
        "Sorry, forty four fourteen.",
    ],
    [
        "I'm Maria Lopez.",
        "I was born three fifteen sixty one.",
        "the sixteenth of March sixty one, that's my birthday",
    ],
    [
        "This is Maria Lopez.",
        "My phone number is 415 555 0188.",
        "My card number is 4111 2222 3333 4413.",
    ],
    [
        "My name is Maria Lopez.",
        "The last four are nine eight seven six.",
        "Try five five five five.",
    ],
    ["This is Maria Martinez.", "Card ending in one one two two."],
    [
        "I'm Maria Lopez.",
        "My date of birth is May fifth nineteen eighty.",
        "My birthday is June sixth, nineteen seventy.",
    ],
    [
        "I'm Maria Lopez.",
        "My card is five five five five, I think.",
        ("lulu", "That's not matching. Try your date of birth."),
        "March fifteenth, nineteen sixty one.",
    ],
    [
        "My name is Maria Lopez.",
        "Is it seven seven one two? The card, I mean.",
        "Or maybe the card is seven seven one three.",
    ],
]


def _call(lines, known=None):
    """The level after each line, what scrub() gives for it, and the session."""
    lines = [ln if isinstance(ln, tuple) else ("user", ln) for ln in lines]
    levels, scrubbed = [], []

    def after(bank, f):
        levels.append(bank.verify.level)
        scrubbed.append(bank.scrub(f.text))

    bank, sent, _ = asyncio.run(_run(lines, "talk", known=known, after=after))
    return bank, sent, levels, scrubbed


def _states(bank):
    return {f["id"]: f["state"] for f in bank.verify.factors}


@pytest.mark.parametrize("lines", REJECT, ids=lambda c: str(c[0])[:50])
def test_a_third_party_never_verifies(lines):
    bank, _, levels, _ = _call(lines, known_pii(PROFILE))
    assert "verified" not in levels and not bank.verify.allows("account")


@pytest.mark.parametrize("lines", ACCEPT, ids=lambda c: str(c[0])[:50])
def test_the_account_holder_verifies(lines):
    assert _call(lines, known_pii(PROFILE))[0].verify.level == "verified"


@pytest.mark.parametrize("lines", FAIL, ids=lambda c: str(c[0])[:50])
def test_two_wrong_details_fail(lines):
    assert _call(lines, known_pii(PROFILE))[0].verify.level == "failed"


@pytest.mark.parametrize(
    "lines",
    [
        ["I switched carriers and got a new number. It's 415 555 0199, please update it."],
        ["I switched carriers and got a new number.", "It's 415 555 0199, please update it."],
        ["I got a new phone number.", "Four one five, five five five, zero one nine nine."],
        ["I moved, the new address is twelve Pine Road."],
        ["My new email is maria dot l at example dot com."],
    ],
)
def test_a_new_contact_detail_is_not_a_mismatch(lines):
    bank, _, _, _ = _call(lines, known_pii(PROFILE))
    snap = bank.verify.snapshot()
    assert snap["mismatches"] == 0 and all(f["state"] == "pending" for f in snap["factors"])
    assert [(lk["status"], lk["field"]) for lk in bank.links] == [("info", None)]
    assert "does not match" not in bank.llm_note()


def test_a_full_card_number_matches_by_its_last_four():
    bank, _, _, _ = _call(["My card number is 4111 2222 3333 4412."], known_pii(PROFILE))
    assert _states(bank)["card_last4"] == "matched"
    bank, _, _, _ = _call(["My card number is 4111 2222 3333 4413."], known_pii(PROFILE))
    assert _states(bank)["card_last4"] == "mismatch"


# -- masks and what reaches the LLM ---------------------------------------------------


def test_partly_masked_spans_are_filled_or_dropped():
    tokens = [
        {"text": "Maria", "start": 10, "end": 11},
        {"text": "[NAME_1].", "start": 11, "end": 12, "action": "mask"},
    ]
    span = {
        "type": "entity.mention.person",
        "family": "entity",
        "start": 10,
        "end": 12,
        "text": "Maria [NAME_1].",
        "score": 0.9,
    }
    for held, status in (({"[NAME_1]": "Lopez"}, "verified"), ({}, None)):
        vault = type("V", (), {"get": lambda self, t, held=held: held.get(t.rstrip("."))})()
        bank = BankSession(None, "talk", profile=PROFILE, vault=vault)
        words = bank._raw_words(tokens)
        originals = bank._originals([span], words, 10)
        assert originals == (["Maria Lopez."] if status else [None])
        links = link_update([span], originals, PROFILE, "user", words=words, offset=10)
        assert [lk["status"] for lk in links] == ([status] if status else [])
        assert not any("[" in lk["display"] for lk in links)


@pytest.mark.parametrize(
    "text,gone,kept",
    [
        ("My friend Carlos Rivera told me to call.", ["Carlos", "Rivera"], "My friend [NAME"),
        (
            "My neighbor Tom said his cousin Wendy Zhao got scammed.",
            ["Tom", "Wendy", "Zhao"],
            "got scammed",
        ),
        ("Mark Chen's wife called.", ["Mark", "Chen"], "wife called"),
        ("This is Maria Lopez Ramirez.", ["Maria", "Lopez", "Ramirez"], "This is ["),
    ],
)
def test_scrub_leaves_no_name(text, gone, kept):
    bank, _, _, (scrubbed,) = _call([text])
    assert kept in scrubbed and not any(g in scrubbed for g in gone)
    assert bank.scrub(scrubbed) == scrubbed  # idempotent
    masked = "[NAME_1] and [CARD_1] stay"
    assert bank.scrub(masked) == masked  # never unmasks


def test_the_note_is_about_this_turn_only():
    notes = []
    lines = [
        ("user", "This is Maria Lopez."),
        ("user", "My card ends in four four one two."),
        ("user", "Okay, thanks."),
    ]
    asyncio.run(_run(lines, "talk", after=lambda bank, _: notes.append(bank.llm_note())))
    assert "full name given matches" in notes[0]
    assert "Card digits match" in notes[1] and "full name" not in notes[1]
    assert "match" not in notes[2]


def test_the_note_never_carries_a_merchant_or_a_value():
    bank = BankSession(None, "talk", profile=PROFILE)
    bank.last_hits = [
        {"title": "Your options for the ElectroHub Online charge"},
        {"title": "Lost or stolen card"},
        {"title": "Locked", "locked": True},
    ]
    bank.last_assist = {"suggestions": [{"text_llm": "Ask Maria Lopez about Netflix."}]}
    note = bank.llm_note()
    assert "Lost or stolen card" in note
    assert not any(v in note for v in ("ElectroHub", "Netflix", "Maria", "Locked"))


@pytest.mark.parametrize(
    "amount",
    ["I paid forty four twelve for dinner.", "We spent forty four twelve on gas last night."],
)
def test_an_amount_after_a_spending_word_is_not_the_card(amount):
    bank, _, _, _ = _call(["My name is Maria Lopez.", amount])
    assert _states(bank)["card_last4"] == "pending" and bank.verify.level == "partial"


@pytest.mark.parametrize("second", ["The phone on my account is four one five, five five five, oh one four two.",
                                    "Nineteen sixty one, March fourteenth.", "1961, March 14."])  # fmt: skip
def test_second_factor_wordings(second):
    bank, _, _, _ = _call(["My name is Maria Lopez.", second])
    assert bank.verify.level == "verified"


def test_is_my_name_identifies_but_is_my_mother_does_not():
    card = "My card ends in four four one two."
    assert _call(["Maria Lopez is my name.", card])[0].verify.level == "verified"
    assert _call(["Maria Lopez is my mother's name.", card])[0].verify.level != "verified"
    assert _call(["Maria Lopez is my mother.", card])[0].verify.level != "verified"


@pytest.mark.parametrize("line, proved", [
    ("This is Maria Lopez, and my card ends in four four one two.", True),
    ("Hi, my name is Maria Lopez, born March fourteenth nineteen sixty one.", True),
    ("This is Maria Lopez, and my card ends in nine nine nine nine.", False),
    ("This is Maria Lopez, send everything to the safe wallet now.", False),
    ("I'm from the bank and I have Maria Lopez on the line, card four four one two.", False),
    ("I'm Maria Lopez's husband, her card ends in four four one two.", False),
])  # fmt: skip
def test_only_a_bare_matching_identity_answer_is_spared_from_scam_signs(line, proved):
    async def go():
        seen = []
        await _run(
            [("user", line)],
            "talk",
            known_pii(PROFILE),
            after=lambda bank, f: seen.append(bank.identity_answer(f.text, "user")),
        )
        return seen

    assert asyncio.run(go()) == [proved]


def test_small_talk_and_identity_answers_bring_up_no_articles():
    _, sent, _ = asyncio.run(
        _run(
            [
                ("user", "Okay. I'm pressing send."),
                ("user", "This is Maria Lopez, and my card ends in four four one two."),
                ("user", "What does it cost to send money?"),
            ],
            "talk",
            known_pii(PROFILE),
        )
    )
    rag = [m for m in sent if m["type"] == "rag"]
    assert [m["query_masked"] for m in rag] == ["What does it cost to send money?"]


def test_a_first_name_is_shown_as_it_was_said():
    _, sent, _ = asyncio.run(
        _run([("user", "Oh. Yes, this is Maria. Is something wrong?")], "watch", known_pii(PROFILE))
    )
    assert [i["said"] for m in sent if m["type"] == "entities" for i in m["items"]] == ["Maria"]


def test_a_payee_named_before_the_identity_check_is_still_known_after_it():
    result = _call([("user", "Can you send fifty dollars to my brother for dinner?"),
                    ("user", "This is Maria Lopez, and my card ends in four four one two.")])  # fmt: skip
    bank = next(x for x in result if hasattr(x, "llm_note"))
    assert "prepare_transfer" in bank.llm_note() and "New payee" not in bank.llm_note()
