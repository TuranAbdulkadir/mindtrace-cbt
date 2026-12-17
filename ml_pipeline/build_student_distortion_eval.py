"""Build disjoint short-sentence student cognitive distortion train & eval sets (EN + TR).

Addresses the domain-shift gap between long therapy forum posts (Shreevastava et al.)
and short 1-2 sentence student utterances spoken/typed in a live classroom demo.
Train and eval phrasings are strictly disjoint.
"""

import csv
import json
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent / "data"


def build_short_train() -> list[dict]:
    """Short distorted student utterances added ONLY to training (disjoint from eval)."""
    samples = [
        ("I'm going to blank out during my presentation and ruin my entire degree.", ["CATASTROPHIZING", "FORTUNE_TELLING"]),
        ("If I slip up on one slide, the whole semester is completely ruined.", ["CATASTROPHIZING", "ALL_OR_NOTHING"]),
        ("One bad quiz means I'm going to fail out of university.", ["CATASTROPHIZING"]),
        ("Sunumda sesim titrerse bütün dönemim yanacak, mahvolacağım.", ["CATASTROPHIZING"]),
        ("If I don't get an A in this class, I'm a total failure.", ["ALL_OR_NOTHING"]),
        ("Either I deliver this speech perfectly or it's a complete disaster.", ["ALL_OR_NOTHING", "CATASTROPHIZING"]),
        ("Bu sınavdan 90 alamazsam tamamen başarısızım demektir.", ["ALL_OR_NOTHING"]),
        ("The professor didn't smile at me, so they definitely think I'm incompetent.", ["MIND_READING"]),
        ("Everyone in the front row is silently judging my English accent.", ["MIND_READING"]),
        ("Arkadaşım mesaja geç döndü, kesin bana kızdı ve benden uzaklaşıyor.", ["MIND_READING"]),
        ("I never get anything right when it matters.", ["OVERGENERALIZATION"]),
        ("Every single time I speak up, I embarrass myself.", ["OVERGENERALIZATION"]),
        ("Hiçbir şeyi tam yapamıyorum, hep aynı hatayı tekrarlıyorum.", ["OVERGENERALIZATION"]),
        ("I feel completely terrified, which proves I'm not ready for psychology.", ["EMOTIONAL_REASONING"]),
        ("Because I feel like a fraud today, I must actually be incompetent.", ["EMOTIONAL_REASONING", "LABELING"]),
        ("Çok kaygılı hissediyorum demek ki kesin kötü bir şey olacak.", ["EMOTIONAL_REASONING"]),
        ("I'm just a lazy, broken person who can't focus.", ["LABELING"]),
        ("I shouldn't ever feel nervous before speaking—I must be weak.", ["SHOULD_STATEMENTS", "LABELING"]),
        ("I should be handling this course without any stress at all.", ["SHOULD_STATEMENTS"]),
        ("That project went okay only because my teammates carried me; my part meant nothing.", ["PERSONALIZATION", "MENTAL_FILTER"]),
        ("The group got a B because of my one paragraph; it's all my fault.", ["PERSONALIZATION"]),
        ("Out of ten good points in feedback, I can only think about the one critical comment.", ["MENTAL_FILTER"]),
        ("Tomorrow's oral exam is going to be humiliating, I know I'll forget everything.", ["FORTUNE_TELLING", "CATASTROPHIZING"]),
        ("Yarın kesin herkesin önünde donup kalacağım ve rezil olacağım.", ["FORTUNE_TELLING", "CATASTROPHIZING"]),
        ("I will never find an internship if this interview feels awkward.", ["FORTUNE_TELLING", "OVERGENERALIZATION"]),
    ]
    return [{"text": t, "has_distortion": 1, "distortions_json": json.dumps(lbls)} for t, lbls in samples]


def build_short_eval() -> list[dict]:
    """Strictly disjoint short distorted student utterances held out ONLY for evaluation."""
    eval_samples = [
        ("I'm going to freeze during tomorrow's presentation and embarrass myself. I never get anything right.", ["CATASTROPHIZING", "OVERGENERALIZATION"]),
        ("If I stutter once in front of the class, my grade is finished.", ["CATASTROPHIZING", "ALL_OR_NOTHING"]),
        ("My lab partner looked bored—they obviously regret pairing up with me.", ["MIND_READING"]),
        ("Nobody ever wants to work with me on group assignments.", ["OVERGENERALIZATION"]),
        ("I feel worthless right now, so my work must be garbage.", ["EMOTIONAL_REASONING"]),
        ("I got an 82 instead of 95, so I basically failed the course.", ["ALL_OR_NOTHING"]),
        ("I must never make mistakes in front of the professor.", ["SHOULD_STATEMENTS"]),
        ("I'm such a failure as a university student.", ["LABELING"]),
        ("All I can remember from the meeting is the one question I couldn't answer.", ["MENTAL_FILTER"]),
        ("Our team lost points today and it's 100% because of me.", ["PERSONALIZATION"]),
        ("I know for a fact I'm going to bomb Monday's seminar.", ["FORTUNE_TELLING"]),
        ("Yarınki sunumda kesin heyecanlanıp rezil olacağım, hiçbir şeyi tam yapamıyorum.", ["CATASTROPHIZING", "OVERGENERALIZATION"]),
        ("Hoca yüzüme bakmadı, kesin sunumumu berbat buldu.", ["MIND_READING"]),
        ("Her zaman en kritik anda her şeyi mahvediyorum zaten.", ["OVERGENERALIZATION"]),
        ("Bu ödevden tam puan alamazsam hiçbir anlamı yok.", ["ALL_OR_NOTHING"]),
        ("İçimde kötü bir his var, demek ki yarın kesin terslik çıkacak.", ["EMOTIONAL_REASONING", "FORTUNE_TELLING"]),
        ("Ben zaten yetersiz ve tembel biriyim.", ["LABELING"]),
        ("Asla bu kadar heyecanlanmamam gerekirdi, kendime yakıştıramıyorum.", ["SHOULD_STATEMENTS"]),
        ("Gruptaki bütün aksaklık benim yüzümden çıktı.", ["PERSONALIZATION"]),
        ("On tane olumlu yorumun içinde sadece o tek eleştiriyi düşünüyorum.", ["MENTAL_FILTER"]),
    ]
    return [{"text": t, "has_distortion": 1, "distortions_json": json.dumps(lbls)} for t, lbls in eval_samples]


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for fname, rows in [
        ("student_distorted_train.csv", build_short_train()),
        ("student_distorted_eval.csv", build_short_eval()),
    ]:
        out = DATA_DIR / fname
        with open(out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["text", "has_distortion", "distortions_json"])
            w.writeheader()
            w.writerows(rows)
        print(f"Wrote {out.name}: {len(rows)} rows")


if __name__ == "__main__":
    main()
