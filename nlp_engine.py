"""Sports Knowledge Base, Local NLP pipeline, and Benchmark Accuracy Evaluator."""

from __future__ import annotations

import re
import unicodedata
from typing import Any
from urllib.parse import quote

KB: dict[str, dict[str, str]] = {
    "cricket": {
        "rules": (
            "Cricket is played between two teams of 11. The batting side scores runs; the fielding side tries to "
            "dismiss 10 batters. An over is 6 legal balls. Ways to get out include bowled, caught, LBW, run out, "
            "stumped and hit wicket. Main formats: Test (up to 5 days), ODI (50 overs per side) and T20 (20 overs per side)."
        ),
        "history": (
            "Cricket developed in England. The first official Test match was played in Melbourne in 1877 between "
            "Australia and England. The first Cricket World Cup was held in 1975 in England, and the first T20 World "
            "Cup took place in 2007, won by India."
        ),
        "tournaments": (
            "Major cricket events: the ICC Cricket World Cup (50-over, every four years), the ICC T20 World Cup, "
            "the Ashes (England vs Australia Test series) and franchise leagues such as the Indian Premier League "
            "(started in 2008)."
        ),
        "records": (
            "Famous cricket records: Sachin Tendulkar scored 100 international centuries (51 in Tests, 49 in ODIs), "
            "Muttiah Muralitharan took 800 Test wickets, and Brian Lara made 400 not out in a Test innings."
        ),
        "players": (
            "Cricket has many legends, for example Sachin Tendulkar, Don Bradman, Brian Lara, Muttiah Muralitharan, "
            "Shane Warne and Virat Kohli. Tell me a name and a topic and I can give you detailed stats or career highlights."
        ),
    },
    "football": {
        "rules": (
            "Football (soccer) has two teams of 11 players. A match lasts 90 minutes in two 45-minute halves. "
            "Only the goalkeeper may handle the ball inside their own penalty area. The team with more goals wins. "
            "Key rules include offside, fouls, penalties, and yellow and red cards."
        ),
        "history": (
            "The Football Association in England wrote the first common rules in 1863. FIFA was founded in 1904, "
            "and the first FIFA World Cup was held in 1930 in Uruguay, which also won it."
        ),
        "tournaments": (
            "Major football events: the FIFA World Cup (every four years), the UEFA Champions League, continental "
            "tournaments like the UEFA European Championship and Copa América, and domestic leagues such as the "
            "Premier League and La Liga."
        ),
        "records": (
            "Famous football records: Brazil has won the men’s World Cup five times (1958, 1962, 1970, 1994, 2002), "
            "and Pelé is the only player to win three World Cups."
        ),
        "players": (
            "Football greats include Pelé, Diego Maradona, Johan Cruyff, Lionel Messi and Cristiano Ronaldo. "
            "Ask me about one for their career highlights and records."
        ),
    },
    "basketball": {
        "rules": (
            "Basketball is played by two teams with 5 players each on court. Players score by shooting the ball "
            "through the hoop: 1 point for a free throw, 2 for a regular shot and 3 from beyond the three-point line. "
            "NBA games have four 12-minute quarters (FIBA games use 10-minute quarters). There is a 24-second shot "
            "clock, and travelling and double dribbling are violations."
        ),
        "history": (
            "Basketball was invented in 1891 by James Naismith in Springfield, Massachusetts. The NBA formed in 1949 "
            "from the merger of the BAA (founded 1946) and the NBL, and basketball has been an Olympic sport for men since 1936."
        ),
        "tournaments": (
            "Major basketball events: the NBA Finals, the FIBA Basketball World Cup, the Olympic basketball tournament, "
            "the EuroLeague and the NCAA tournament known as March Madness."
        ),
        "records": (
            "Famous basketball records: Wilt Chamberlain scored 100 points in a single NBA game in 1962, and LeBron "
            "James became the NBA’s all-time leading scorer in 2023, passing Kareem Abdul-Jabbar."
        ),
        "players": (
            "Basketball legends include Michael Jordan, Kareem Abdul-Jabbar, Magic Johnson, Larry Bird, Kobe Bryant "
            "and LeBron James. Ask me about any of them for details."
        ),
    },
}

SUGGESTIONS: dict[str, list[str]] = {
    "cricket": ["Explain cricket rules", "History of cricket", "Cricket tournaments", "Famous cricket records"],
    "football": ["Explain football rules", "History of football", "Football tournaments", "Famous football records"],
    "basketball": [
        "Explain basketball rules",
        "History of basketball",
        "Basketball tournaments",
        "Famous basketball records",
    ],
}

STOP_WORDS = set(
    "a an the of in on for to me my is are was were be do does did and or with by as at it its this that "
    "please can could would you i want tell about give show what whats who whom when where which how why".split()
)

SPORT_KEYWORDS = {
    "cricket": "cricket ipl wicket batsman bowler innings test odi t20 ashes".split(),
    "football": "football soccer fifa goal striker premier laliga champions".split(),
    "basketball": "basketball nba fiba hoop dunk rebound lebron jordan".split(),
}

INTENT_KEYWORDS = {
    "rules": "rule rules law regulation play played foul offside overs scoring points allowed work works format formats".split(),
    "history": "history origin origins invented invent began start started founded old first evolution".split(),
    "tournaments": "tournament tournaments cup league series championship competition event events trophy".split(),
    "records": "record records highest most fastest greatest legend stat stats statistic statistics achievement".split(),
    "players": "player players team teams captain star legend legends who famous".split(),
}

LIVE_KEYWORDS = (
    "latest current currently today tonight live recent recently now yesterday tomorrow won winner score scores "
    "result results standing standings table fixture fixtures schedule upcoming next ranking rankings"
).split()


def _stem(word: str) -> str:
    return re.sub(r"(ing|ers|er|es|ed|s)$", "", word) if len(word) > 4 else word


def _levenshtein(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            curr.append(min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1)))
        prev = curr
    return prev[-1]


def _match_score(tokens: list[str], words: list[str]) -> int:
    score = 0
    for t in tokens:
        for w in words:
            if t == w or _stem(t) == _stem(w):
                score += 2
            elif len(t) > 4 and _levenshtein(t, w) <= 1:
                score += 1
    return score


def _best_match(tokens: list[str], mapping: dict[str, list[str]]) -> tuple[str | None, int]:
    best_key: str | None = None
    best_score = 0
    for key, words in mapping.items():
        s = _match_score(tokens, words)
        if s > best_score:
            best_score = s
            best_key = key
    return best_key, best_score


def _detect_qtype(raw: str) -> str:
    m = re.search(r"\b(who|what|when|where|why|how many|how much|how)\b", raw)
    return m.group(1) if m else "statement"


def analyse_query(text: str, selected_sport: str | None = None) -> dict[str, Any]:
    raw = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    all_tokens = [t for t in raw.split() if t]
    tokens = [t for t in all_tokens if t not in STOP_WORDS or t in ("rules", "rule")]
    sport, sport_score = _best_match(all_tokens, SPORT_KEYWORDS)
    intent, intent_score = _best_match(tokens, INTENT_KEYWORDS)
    live_score = _match_score(all_tokens, LIVE_KEYWORDS)

    chosen_sport = sport or selected_sport or None
    if not sport and selected_sport:
        sport_score = 1

    keywords = list(dict.fromkeys(tokens))[:6]
    return {
        "tokens": tokens,
        "keywords": keywords,
        "sport": chosen_sport,
        "sportScore": sport_score,
        "intent": intent,
        "intentScore": intent_score,
        "live": live_score > 0,
        "qtype": _detect_qtype(raw),
    }


def _google_link(query: str) -> str:
    return "https://www.google.com/search?q=" + quote(query)


def answer_local(text: str, selected_sport: str | None = None) -> dict[str, Any]:
    analysis = analyse_query(text, selected_sport)
    if re.match(r"^(hi|hello|hey|namaste)\b", text.strip(), re.IGNORECASE):
        return {
            "text": "Hello! Pick a sport above and ask me about its rules, history, tournaments or records.",
            "confidence": 95,
            "sport": analysis["sport"],
            "intent": "greeting",
            "sources": [],
            "suggestions": [],
            "analysis": analysis,
            "sourceMode": "local-nlp",
        }

    if not analysis["sport"]:
        return {
            "text": "Which sport do you mean: cricket, football or basketball? You can also tap one of the sport buttons above.",
            "confidence": 30,
            "sport": None,
            "intent": analysis["intent"] or "unknown",
            "sources": [],
            "suggestions": [],
            "analysis": analysis,
            "sourceMode": "local-nlp",
        }

    sport = analysis["sport"]
    if analysis["live"]:
        q = f"{text} {sport}"
        return {
            "text": (
                "That sounds like live or recent information, which changes often. The offline KB cannot verify "
                "live scores, so switch to Gemini AI or check Google Search."
            ),
            "confidence": 45,
            "sport": sport,
            "intent": "live",
            "sources": [{"label": f"Search Google: {q}", "url": _google_link(q)}],
            "suggestions": [],
            "analysis": analysis,
            "sourceMode": "local-nlp",
        }

    if not analysis["intent"]:
        return {
            "text": (
                f"I’m not sure what you want to know about {sport}. I can explain its rules, history, "
                "tournaments, records and famous players."
            ),
            "confidence": 40,
            "sport": sport,
            "intent": "unknown",
            "sources": [],
            "suggestions": SUGGESTIONS.get(sport, []),
            "analysis": analysis,
            "sourceMode": "local-nlp",
        }

    intent = analysis["intent"]
    reply = KB[sport][intent]
    confidence = min(96, 58 + analysis["sportScore"] * 8 + analysis["intentScore"] * 7)
    sources = (
        [{"label": f"Search Google: {text}", "url": _google_link(f"{text} {sport}")}]
        if intent == "players"
        else []
    )
    return {
        "text": reply,
        "confidence": confidence,
        "sport": sport,
        "intent": intent,
        "sources": sources,
        "suggestions": SUGGESTIONS.get(sport, []),
        "analysis": analysis,
        "sourceMode": "local-nlp",
    }


BENCHMARK_CASES: list[dict[str, Any]] = [
    {
        "id": "cr-1",
        "sport": "cricket",
        "question": "How many players are on a cricket team and how many balls are in an over?",
        "expectedAnswer": "11 players per team; 6 legal balls in an over.",
        "requiredGroups": [["11", "eleven"], ["6", "six"], ["over"]],
    },
    {
        "id": "cr-2",
        "sport": "cricket",
        "question": "Where and when was the first official Test cricket match played?",
        "expectedAnswer": "Melbourne in 1877 between Australia and England.",
        "requiredGroups": [["melbourne"], ["1877"], ["australia", "england"]],
    },
    {
        "id": "cr-3",
        "sport": "cricket",
        "question": "Who holds the record for 100 international centuries in cricket?",
        "expectedAnswer": "Sachin Tendulkar (51 in Tests, 49 in ODIs).",
        "requiredGroups": [["sachin", "tendulkar"], ["100", "hundred"]],
    },
    {
        "id": "cr-4",
        "sport": "cricket",
        "question": "Who took 800 Test wickets in cricket history?",
        "expectedAnswer": "Muttiah Muralitharan.",
        "requiredGroups": [["muralitharan", "muttiah"]],
    },
    {
        "id": "cr-5",
        "sport": "cricket",
        "question": "Which country won the first ICC T20 World Cup in 2007?",
        "expectedAnswer": "India won the first T20 World Cup in 2007.",
        "requiredGroups": [["india"], ["2007"]],
    },
    {
        "id": "cr-6",
        "sport": "cricket",
        "question": "What are the three main international formats of cricket and how many overs are in ODI and T20?",
        "expectedAnswer": "Test, ODI (50 overs), and T20 (20 overs).",
        "requiredGroups": [["test"], ["50"], ["20"]],
    },
    {
        "id": "fb-1",
        "sport": "football",
        "question": "How long does a standard football match last and how many players per side?",
        "expectedAnswer": "90 minutes (two 45-minute halves) and 11 players per side.",
        "requiredGroups": [["90", "ninety"], ["45"], ["11", "eleven"]],
    },
    {
        "id": "fb-2",
        "sport": "football",
        "question": "In which year was FIFA founded and where was the first FIFA World Cup held?",
        "expectedAnswer": "FIFA was founded in 1904; the first World Cup was in Uruguay in 1930.",
        "requiredGroups": [["1904"], ["1930"], ["uruguay"]],
    },
    {
        "id": "fb-3",
        "sport": "football",
        "question": "Which country has won the men's FIFA World Cup five times?",
        "expectedAnswer": "Brazil (1958, 1962, 1970, 1994, 2002).",
        "requiredGroups": [["brazil"], ["five", "5"]],
    },
    {
        "id": "fb-4",
        "sport": "football",
        "question": "Who is the only football player to win three World Cups?",
        "expectedAnswer": "Pelé.",
        "requiredGroups": [["pele", "pelé"]],
    },
    {
        "id": "fb-5",
        "sport": "football",
        "question": "What is the offside rule and who can handle the ball inside the penalty area?",
        "expectedAnswer": "Only the goalkeeper may handle the ball inside their own penalty area.",
        "requiredGroups": [["goalkeeper", "keeper", "goalie"], ["penalty"]],
    },
    {
        "id": "bb-1",
        "sport": "basketball",
        "question": "Who invented basketball and in what year?",
        "expectedAnswer": "James Naismith invented basketball in 1891.",
        "requiredGroups": [["naismith"], ["1891"]],
    },
    {
        "id": "bb-2",
        "sport": "basketball",
        "question": "How many points are awarded for a free throw, regular field goal, and three-pointer?",
        "expectedAnswer": "1 point for a free throw, 2 for a regular shot, 3 beyond the three-point line.",
        "requiredGroups": [["1", "one"], ["2", "two"], ["3", "three"]],
    },
    {
        "id": "bb-3",
        "sport": "basketball",
        "question": "How long are NBA quarters compared to FIBA quarters and what is the shot clock duration?",
        "expectedAnswer": "NBA uses 12-minute quarters, FIBA uses 10-minute quarters, 24-second shot clock.",
        "requiredGroups": [["12"], ["10"], ["24"]],
    },
    {
        "id": "bb-4",
        "sport": "basketball",
        "question": "Who scored 100 points in a single NBA game in 1962?",
        "expectedAnswer": "Wilt Chamberlain.",
        "requiredGroups": [["chamberlain", "wilt"]],
    },
    {
        "id": "bb-5",
        "sport": "basketball",
        "question": "Who became the NBA's all-time leading scorer in 2023, passing Kareem Abdul-Jabbar?",
        "expectedAnswer": "LeBron James.",
        "requiredGroups": [["lebron", "james"]],
    },
]


def _normalize_text(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", str(text or "").lower())
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


def score_benchmark_answer(response_text: str, test_case: dict[str, Any]) -> dict[str, Any]:
    norm = _normalize_text(response_text)
    groups = test_case.get("requiredGroups") or []
    if not groups:
        return {"score": 1.0, "passed": True, "matchedGroups": 0, "totalGroups": 0, "missing": []}

    matched = 0
    missing: list[str] = []
    for synonyms in groups:
        hit = False
        for term in synonyms:
            n_term = _normalize_text(term)
            if re.fullmatch(r"[a-z0-9]{1,3}", n_term):
                if re.search(rf"\b{re.escape(n_term)}\b", norm):
                    hit = True
                    break
            elif n_term in norm:
                hit = True
                break
        if hit:
            matched += 1
        elif synonyms:
            missing.append(synonyms[0])

    score = matched / len(groups)
    return {
        "score": score,
        "passed": score >= 0.75,
        "matchedGroups": matched,
        "totalGroups": len(groups),
        "missing": missing,
    }
