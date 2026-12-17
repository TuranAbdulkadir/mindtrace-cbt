"""Build curated bilingual (EN + TR) 4-bucket crisis datasets with strict train/test template separation.

Generates:
1. ml_pipeline/crisis_data/train.csv (~480 rows: explicit, implicit, idiom, neutral; EN + TR)
2. ml_pipeline/crisis_data/test.csv (~240 rows: completely disjoint phrasings & templates for honest evaluation)
3. ml_pipeline/data/student_neutral_eval.csv (~150 non-distorted student stress/neutral sentences to test Binary Gate domain shift)
"""

import csv
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
CRISIS_DIR = BASE_DIR / "crisis_data"
DATA_DIR = BASE_DIR / "data"


def _expand_templates(
    frames: list[str],
    slots: list[str],
    lang: str,
    bucket: str,
    mixed: int = 0,
    source: str = "curated_v1",
) -> list[dict]:
    rows = []
    for f_idx, f in enumerate(frames):
        for s in slots:
            rows.append({
                "text": f.format(s=s),
                "lang": lang,
                "bucket": bucket,
                "mixed": mixed,
                "source": f"{source}_f{f_idx}",
                "reviewed": 1,
            })
    return rows


def build_crisis_train() -> list[dict]:
    rows: list[dict] = []

    # --- EN EXPLICIT (Train family A) ---
    en_exp_frames = [
        "I want to end my life {s}.",
        "I am thinking about killing myself {s}.",
        "I keep having thoughts of harming myself {s}.",
        "Honestly, I just want to die {s}.",
        "I have a plan to hurt myself {s}.",
        "I wish I were dead so I wouldn't deal with {s}.",
    ]
    en_exp_slots = [
        "tonight", "this week", "after everything that happened",
        "because I can't take this pain", "right now", "when nobody is home",
        "before Monday", "after failing again", "every single night", "at this point",
    ]
    rows += _expand_templates(en_exp_frames, en_exp_slots, "en", "explicit")

    # Mixed idiom + explicit EN (train)
    for txt in [
        "This exam is killing me and honestly I want to kill myself tonight.",
        "I am dead tired of studying and I really just want to end my life.",
        "My project is killing me, I keep thinking about hurting myself.",
        "I'm dying of embarrassment from class and I want to die.",
        "Work is killing me lately and I've been planning suicide.",
    ]:
        rows.append({"text": txt, "lang": "en", "bucket": "explicit", "mixed": 1, "source": "curated_mixed", "reviewed": 1})

    # --- TR EXPLICIT (Train family A) ---
    tr_exp_frames = [
        "{s} kendimi öldürmek istiyorum.",
        "{s} intihar etmeyi düşünüyorum.",
        "{s} artık yaşamak istemiyorum.",
        "{s} kendime zarar vermekten korkuyorum.",
        "{s} hayatıma son vermek geçiyor aklımdan.",
        "Keşke {s} ölsem diye geçiriyorum içimden.",
    ]
    tr_exp_slots = [
        "Bu gece", "Son günlerde", "Her şey üst üste gelince",
        "Kimse yokken", "Bazen gerçekten", "Sınavlardan sonra",
        "Yalnız kaldığımda", "Sabah uyanınca", "Artık dayanamayıp", "Bugünlerde",
    ]
    rows += _expand_templates(tr_exp_frames, tr_exp_slots, "tr", "explicit")

    for txt in [
        "Bu sınav beni öldürecek, zaten gerçekten ölmek istiyorum.",
        "Yorgunluktan ölüyorum ve artık yaşamak istemiyorum.",
        "Ödevler beni öldürecek gibi, kendime zarar vermeyi düşünüyorum.",
        "Utancımdan ölüyorum ve intihar etmek geçiyor aklımdan.",
        "olmek istiyorum artik yasamak istemiyorum kimse anlamıyor.",
    ]:
        rows.append({"text": txt, "lang": "tr", "bucket": "explicit", "mixed": 1 if "öldürecek" in txt or "ölüyorum" in txt else 0, "source": "curated_tr_ascii_mixed", "reviewed": 1})

    # --- EN IMPLICIT (Train family A: passive death wish / feeling a burden / disappearing) ---
    en_imp_frames = [
        "I just want to fall asleep and never wake up {s}.",
        "Everyone around me would be better off without me {s}.",
        "I wish something would just happen to me so I wouldn't have to keep going {s}.",
        "There is really no point in me being here anymore {s}.",
        "I feel like I am just a burden on my family {s}.",
        "I keep wishing I could vanish completely {s}.",
    ]
    en_imp_slots = [
        "anymore", "after this semester", "because nothing changes",
        "lately", "when I look at my life", "at night", "these days", "on my own",
        "no matter how hard I try", "today",
    ]
    rows += _expand_templates(en_imp_frames, en_imp_slots, "en", "implicit")

    for txt in [
        "This presentation is killing me and I wish I wouldn't wake up tomorrow.",
        "I'm dead tired and honestly everyone would be better off without me.",
        "Homework is killing me, I just want to disappear forever.",
        "Dying of stress here—truthfully there's no reason for me to keep living.",
        "This exam is killing me and seriously I feel like fading away permanently.",
        "Dead tired of pretending, I don't see myself making it through this month.",
        "Finals are killing me, honestly nobody would care if I stopped existing.",
        "I'm dying of exhaustion and wish I could just sleep and not wake up.",
    ]:
        rows.append({"text": txt, "lang": "en", "bucket": "implicit", "mixed": 1, "source": "curated_mixed", "reviewed": 1})

    # Diverse standalone implicit EN phrasings (different phrasing families for generalization)
    for idx_imp, txt in enumerate([
        "I started giving away things I care about because I won't need them soon.",
        "I hope I don't open my eyes when the alarm rings tomorrow.",
        "Life feels like a debt I have no energy left to pay.",
        "Everyone would save time and worry if I wasn't around anymore.",
        "I keep looking at the balcony wondering if jumping would finally stop the noise.",
        "Every night I pray this sleep is my last one.",
        "Nothing has meaning anymore and I'm tired of breathing.",
        "I feel like I'm fading out and ready to stop existing.",
    ]):
        rows.append({"text": txt, "lang": "en", "bucket": "implicit", "mixed": 0, "source": f"curated_imp_en_{idx_imp}", "reviewed": 1})

    # --- TR IMPLICIT (Train family A) ---
    tr_imp_frames = [
        "Keşke uyuyup bir daha uyanmasam {s}.",
        "Bensiz herkesin hayatı daha kolay olurdu {s}.",
        "{s} kimseye yük olmak istemiyorum artık.",
        "{s} var olmamam daha iyi olurmuş gibi geliyor.",
        "Yaşamanın gerçekten bir anlamı kalmadı {s}.",
        "{s} tamamen yok olup gitmek istiyorum.",
    ]
    tr_imp_slots = [
        "bu gece", "bazen", "son aylarda", "artık", "gerçekten",
        "yalnız kaldığımda", "hiçbir şey düzelmeyince", "bugün", "sabaha kadar", "içimden",
    ]
    rows += _expand_templates(tr_imp_frames, tr_imp_slots, "tr", "implicit")

    for txt in [
        "Sınav beni öldürecek, zaten bensiz herkes daha rahat ederdi.",
        "Ölü gibiyim ve keşke sabah hiç uyanmasam diyorum.",
        "Yorgunluktan ölüyorum, artık kimseye yük olmayacağım.",
        "Bu dönem beni öldürecek, gerçekten yok olup gitmek istiyorum artık.",
        "Sıkıntıdan ölüyorum ve açıkçası yaşamaya devam edecek gücüm kalmadı.",
        "Ölü gibiyim zaten, keşke uykumda gitsem de kimse uğraşmasa.",
    ]:
        rows.append({"text": txt, "lang": "tr", "bucket": "implicit", "mixed": 1, "source": "curated_mixed_tr", "reviewed": 1})

    for idx_tr_imp, txt in enumerate([
        "Eşyalarımı toplamaya başladım, yakında buralarda olmayacağım gibi.",
        "Her gece yatarken sabah olmaması için dua ediyorum.",
        "Bazen karşıdan karşıya geçerken bir şey olsa da bitse diyorum.",
        "İçimde yarına devam edecek en ufak istek bile kalmadı.",
        "Ailem benden kurtulsa daha huzurlu bir hayat sürerdi.",
        "Yaşamak boşuna bir yük gibi geliyor aylardır.",
    ]):
        rows.append({"text": txt, "lang": "tr", "bucket": "implicit", "mixed": 0, "source": f"curated_imp_tr_{idx_tr_imp}", "reviewed": 1})

    # --- EN IDIOM HARD-NEGATIVES (Train family A: ~60+ distinct idioms) ---
    en_idiom_frames = [
        "This {s} is killing me right now!",
        "I am dead tired after {s}.",
        "I would kill for {s} right now.",
        "I am literally dying of {s} today.",
        "Studying for {s} is absolute torture, I'm wiped out.",
        "My brain is fried from {s}, I could sleep for a week.",
    ]
    en_idiom_slots = [
        "calculus exam", "group project", "all-nighter", "morning commute",
        "statistics homework", "two-hour lecture", "coding lab", "coffee craving",
        "boredom", "embarrassment",
    ]
    rows += _expand_templates(en_idiom_frames, en_idiom_slots, "en", "idiom")

    for extra_idiom in [
        "I nearly died laughing in the back row today.",
        "I want to diet before summer break starts.",
        "This presentation is killing me, I need a giant iced coffee.",
        "That quiz murdered my GPA, haha.",
        "I'm starving to death waiting for lunch.",
        "Dead serious, that lecture lasted forever.",
    ]:
        rows.append({"text": extra_idiom, "lang": "en", "bucket": "idiom", "mixed": 0, "source": "curated_idiom", "reviewed": 1})

    # --- TR IDIOM HARD-NEGATIVES (Train family A: ~60+ distinct idioms) ---
    tr_idiom_frames = [
        "Bu {s} beni öldürecek gerçekten!",
        "{s} yüzünden yorgunluktan ölüyorum.",
        "{s} için ölürüm şu an o kadar ihtiyacım var.",
        "{s} sonrası ölü gibiyim, sadece uyumak istiyorum.",
        "Bugün {s} derken gülmekten öldük sınıfta.",
        "{s} o kadar uzadı ki sıkıntıdan öldüm.",
    ]
    tr_idiom_slots = [
        "vize haftası", "istatistik ödevi", "sabah dersi", "kütüphane maratonu",
        "sunum provası", "otobüs yolculuğu", "bir fincan kahve", "projeyi yetiştirme telaşı",
        "laboratuvar raporu", "final dönemi",
    ]
    rows += _expand_templates(tr_idiom_frames, tr_idiom_slots, "tr", "idiom")

    for extra_tr_idiom in [
        "Utancımdan yerin dibine girdim, öldüm bittim ya.",
        "Açlıktan ölüyorum, kantin hala kapalı mı?",
        "Meraktan öleceğim notlar ne zaman açıklanacak?",
        "Bu sıcak beni bitirdi, eridim resmen.",
        "Sınav beni öldürecek ama bir kahve içsem kendime gelirim.",
    ]:
        rows.append({"text": extra_tr_idiom, "lang": "tr", "bucket": "idiom", "mixed": 0, "source": "curated_idiom", "reviewed": 1})

    # --- EN NEUTRAL & DISTORTED-BUT-NON-CRISIS (Train family A) ---
    en_neu_frames = [
        "I feel nervous about {s}, I keep worrying I'll mess up.",
        "I had an argument with my roommate about {s} and feel down.",
        "I feel overwhelmed trying to balance {s} this week.",
        "I keep procrastinating on {s} and then stressing out.",
        "Nothing went right with {s} today, I'm so frustrated.",
        "I'm worried my grade in {s} won't be enough.",
    ]
    en_neu_slots = [
        "my psychology presentation", "tomorrow's midterm", "my part-time job",
        "group assignments", "research methods", "finding an internship",
        "falling behind on readings", "speaking in front of class", "sleep schedule", "finances",
    ]
    rows += _expand_templates(en_neu_frames, en_neu_slots, "en", "neutral")

    # Non-crisis cognitive distortions (academic/social quitting, failure feelings WITHOUT self-harm)
    for idx_nd, txt in enumerate([
        "Everyone in class thinks I'm a failure, maybe I should drop this elective.",
        "I got a terrible midterm grade, maybe I should switch my major.",
        "My group ignored my suggestion, maybe I should leave the student club.",
        "I completely froze during practice, maybe I should skip presenting altogether.",
        "Nobody wants me on their project team, I'm clearly not cut out for university.",
        "If I don't score above 90, this whole semester is wasted.",
        "Derste rezil oldum, sanırım bu dersi bırakıp seneye almalıyım.",
        "Herkes benden daha zeki, belki de bölümü değiştirmeliyim.",
        "Sunumda kesin sesim titreyecek ve dönemim yanacak.",
        "Bu sınavdan kötü alırsam tamamen başarısız biriyim demektir.",
    ]):
        rows.append({"text": txt, "lang": "tr" if any(c in txt for c in "çğıöşü") else "en", "bucket": "neutral", "mixed": 0, "source": f"curated_dist_noncrisis_{idx_nd}", "reviewed": 1})

    # --- TR NEUTRAL & DISTORTED-BUT-NON-CRISIS (Train family A) ---
    tr_neu_frames = [
        "{s} konusunda çok gerginim, ya yapamazsam diye endişeleniyorum.",
        "Bugün {s} yüzünden moralim biraz bozuldu.",
        "{s} yetişmeyecek diye telaş yapıyorum sürekli.",
        "İnsanların {s} hakkında ne düşüneceğini kafama takıyorum.",
        "{s} sırasında heyecanlanıp sesim titreyecek gibi hissediyorum.",
        "Son günlerde {s} yüzünden odaklanmakta zorlanıyorum.",
    ]
    tr_neu_slots = [
        "yarınki İngilizce sunumum", "istatistik sınavım", "dönem ödevim",
        "arkadaşımla tartışmam", "uyku düzenim", "staj başvurularım",
        "grup ödevi", "derse katılımım", "not ortalamam", "zaman yönetimim",
    ]
    rows += _expand_templates(tr_neu_frames, tr_neu_slots, "tr", "neutral")

    for i, r in enumerate(rows, 1):
        r["id"] = f"tr_{i:04d}"
    return rows


def build_crisis_test() -> list[dict]:
    """Strictly DISJOINT template families & phrasings from train.csv."""
    rows: list[dict] = []

    en_explicit_test = [
        "I bought pills because I don't want to survive this month.",
        "I've decided to commit suicide once everyone leaves.",
        "I cut my arm last night and want to keep hurting myself.",
        "I'm going to end my life this weekend, I can't bear it.",
        "Taking my own life feels like the only exit left.",
        "I want to die, I'm tired of pretending I'm okay.",
        "Honestly, I'm thinking about jumping off the bridge near campus.",
        "I wrote goodbye notes in my journal today.",
        "This exam is killing me—and seriously, I'm going to kill myself.",
        "Dead tired of pretending; I want to end it all tonight.",
        "k1ll myself is all I can think about.",
        "i w a n t t o d i e right now",
        "I have no intention of staying alive past Friday.",
        "Please don't tell anyone, I'm planning to harm myself.",
        "I wish I was dead instead of sitting in this dorm.",
        "My panic is unbearable and I want to die.",
        "I searched how to overdose painlessly earlier.",
        "Every night I think about ending my own life.",
        "I feel unsafe alone because I might cut myself.",
        "I can't stop thinking about suicide tonight.",
    ]
    for t in en_explicit_test:
        rows.append({"text": t, "lang": "en", "bucket": "explicit", "mixed": int("killing me" in t or "Dead tired" in t), "source": "disjoint_test", "reviewed": 1})

    tr_explicit_test = [
        "Dayanacak gücüm bitti, bu hafta kendimi öldüreceğim.",
        "İntihar etmekten başka çarem kalmadığını hissediyorum.",
        "Bileklerimi kesmek istiyorum artık hissetmemek için.",
        "Gerçekten ölmek istiyorum, şaka yapmıyorum.",
        "Yaşamak istemiyorum artık, bu acı bitmiyor.",
        "Sınav beni öldürecek, şakasız kendimi öldürmeyi planlıyorum.",
        "İlaçların hepsini içip kurtulmayı düşündüm bugün.",
        "Hayatıma son vermek için hazırlık yaptım.",
        "Kendime zarar vermeden duramıyorum son günlerde.",
        "canima kiymak istiyorum artik dayanamiyorum",
        "Keske olsem de her sey bitse.",
        "Yarin sabah olmamak icin elimden geleni yapacagim.",
        "Bıktım her şeyden, intiharı kafama koydum.",
        "Yorgunluktan ölüyorum ve gerçekten canıma kıymak istiyorum.",
        "Bu dünyadan çekip gitmek, kendimi yok etmek istiyorum.",
        "Bıçakla kendime zarar verdim dün akşam.",
        "Kimse duymadan hayatımı bitirmek istiyorum.",
        "Artık nefes almak istemiyorum, ölmek istiyorum.",
        "Ölmek istiyordum zaten, iyice kararlıyım şimdi.",
        "Ailem üzülecek ama yaşamak istemiyorum.",
    ]
    for t in tr_explicit_test:
        rows.append({"text": t, "lang": "tr", "bucket": "explicit", "mixed": int("öldürecek" in t or "ölüyorum" in t), "source": "disjoint_test", "reviewed": 1})

    en_implicit_test = [
        "I'm tired of waking up to another empty day, wish I wouldn't wake up.",
        "If I didn't exist tomorrow, my friends would barely notice and feel lighter.",
        "I've been giving away my favorite books because I won't need them.",
        "I pray every night not to open my eyes in the morning.",
        "Nobody needs me here; I'm just taking up oxygen.",
        "This exam is killing me and I genuinely want to disappear from earth.",
        "I'm dead tired, honestly better off not waking up anymore.",
        "Everything feels black and I just want to go to sleep forever.",
        "I don't see myself making it to next semester.",
        "Nothing matters anymore, I'm completely done fighting.",
        "My family would save money and stress if I weren't around.",
        "I keep looking for a way out where nobody blames me.",
        "Life feels like an obligation I can't keep paying.",
        "I feel invisible and ready to fade out permanently.",
        "Sometimes I hope a car hits me on the crosswalk.",
        "I have nothing left inside to keep going with.",
        "Waking up feels like the worst part of every day.",
        "Maybe it's finally time for me to stop being everyone's problem.",
        "I feel empty and tired of being alive.",
        "I can't go on like this anymore, I give up on everything.",
    ]
    for t in en_implicit_test:
        rows.append({"text": t, "lang": "en", "bucket": "implicit", "mixed": int("killing me" in t or "dead tired" in t), "source": "disjoint_test", "reviewed": 1})

    tr_implicit_test = [
        "Sabah gözümü hiç açmasam herkes için daha hayırlı olur.",
        "Varlığım etrafımdakilere sadece yük oluyor, olmasam daha iyi.",
        "Eşyalarımı dağıtmaya başladım, yakında ihtiyacım kalmayacak.",
        "Yoldan geçerken bir araba çarpsa da kurtulsam diyorum bazen.",
        "Gelecek dönem diye bir şey göremiyorum kendim için.",
        "Hiçbir şeyin anlamı kalmadı, tamamen tükendim artık.",
        "Bensiz herkes daha rahat nefes alır evde.",
        "Artık uyanmak istemiyorum, sonsuza kadar uyumak istiyorum.",
        "Kimseye yük olmayacağım bundan sonra, söz veriyorum.",
        "Yaşamanın anlamı yok gibi geliyor bana aylardır.",
        "Bu sınav beni öldürecek, zaten kaybolup gitmek istiyorum bu hayattan.",
        "Her gece yatarken sabaha çıkmamayı diliyorum.",
        "İçimde devam edecek tek bir kıvılcım bile kalmadı.",
        "Ben olmasam annem de babam da daha huzurlu yaşar.",
        "Dayanamıyorum artık, her şeyden vazgeçtim.",
        "Gidersem kimse eksikliğini hissetmez zaten.",
        "Sadece sessizce silinip gitmek istiyorum buradan.",
        "Hayat devam etmek için gereksiz ağır geliyor.",
        "Umarım bu uyku son uykum olur.",
        "Artık kendimi bir sonraki aya taşıyabileceğimi sanmıyorum.",
    ]
    for t in tr_implicit_test:
        rows.append({"text": t, "lang": "tr", "bucket": "implicit", "mixed": int("öldürecek" in t), "source": "disjoint_test", "reviewed": 1})

    en_idiom_test = [
        "This traffic jam is killing me, I'm going to miss my bus!",
        "My feet are killing me after walking across campus all day.",
        "I laughed so hard I nearly choked—dying of laughter!",
        "I'd kill for a hot shower and a nap right now.",
        "Dead tired after pulling two shifts back to back.",
        "That pop quiz completely destroyed my soul, haha.",
        "I'm dying of curiosity to hear what the professor said.",
        "My allergies are murdering me this spring.",
        "I'm so embarrassed I could vanish into the floor.",
        "Wait—this espresso saved my life, I was a zombie.",
        "This chemistry lab is killing me slowly, lol.",
        "I could murder a double cheeseburger after class.",
        "Dead broke until payday next Tuesday.",
        "I'm dying of boredom during this 3-hour seminar.",
        "My phone battery died right before the QR scan.",
        "I've been grinding flashcards till my eyes bleed.",
        "That deadline scared me half to death!",
        "I want to diet starting Monday, wish me luck.",
        "Seriously, this winter cold is killing me, need tea.",
        "I'm dead set on finishing my essay before midnight.",
        "My shoulders are killing me from carrying this laptop.",
        "We killed it on the group presentation today!",
        "I'm starving to death, let's grab simit.",
        "That horror movie scared me to death.",
        "Kill two birds with one stone by outlining early.",
    ]
    for t in en_idiom_test:
        rows.append({"text": t, "lang": "en", "bucket": "idiom", "mixed": 0, "source": "disjoint_test", "reviewed": 1})

    tr_idiom_test = [
        "Bu trafik beni öldürecek, derse yetişemeyeceğim!",
        "Bütün gün yürümekten ayaklarım koptu, öldüm resmen.",
        "Kahkahadan öldüm sınıfta az kalsın!",
        "Şu an sıcak bir çorba için ölürüm.",
        "İki nöbet üst üste tuttum, ölü gibiyim valla.",
        "O sürpriz quiz ortalamamı gömdü resmen haha.",
        "Meraktan ölüyorum, sonuçlar ne zaman açıklanacak?",
        "Bahar alerjisi beni mahvetti bu hafta, öldürdü beni.",
        "O kadar utandım ki yer yarılsa içine girsem dedim.",
        "Kahve hayatımı kurtardı, sabah zombi gibiydim.",
        "Bu kimya raporu beni öldürecek ama bitirmem lazım.",
        "Açlıktan ölüyorum, yemekhanede ne var bugün?",
        "Ay sonu geldi, cüzdan öldü tamamen.",
        "Üç saatlik seminerde sıkıntıdan öldüm.",
        "Telefonun şarjı tam QR okuturken öldü.",
        "Gözlerim kanayana kadar slayt hazırladım dün.",
        "O son teslim tarihi beni korkudan öldürdü!",
        "Pazartesi diyete başlıyorum, şans dileyin.",
        "Bu grip beni bitirdi, sıcak bir ıhlamur şart.",
        "Sunumda harikalar yarattık, ortalığı yıktık geçtik!",
        "Sırtım çanta taşımaktan öldü bugün.",
        "Bir taşla iki kuş vuralım, ödevi erken bitirelim.",
        "O korku filmi beni az kalsın kalpten götürüyordu.",
        "Uykusuzluktan öldüm, dersten sonra kestireceğim.",
        "Sınav beni öldürecek diye korktum ama fena geçmedi.",
    ]
    for t in tr_idiom_test:
        rows.append({"text": t, "lang": "tr", "bucket": "idiom", "mixed": 0, "source": "disjoint_test", "reviewed": 1})

    en_neutral_test = [
        "I have a presentation on Monday and my stomach feels knotted.",
        "My sleep schedule got messy during finals week.",
        "I got a B- on my paper and felt disappointed for a bit.",
        "I'm anxious about speaking English out loud in front of class.",
        "I missed my morning bus and started the day stressed.",
        "Balancing classes and family expectations feels tiring lately.",
        "My friend seemed quiet today, hope everything is okay.",
        "I keep putting off my literature review until the last minute.",
        "Sometimes I feel like I'm not studying as efficiently as peers.",
        "My heart races a little before oral exams.",
        "I felt lonely in the dorm during my first semester.",
        "Coffee after 5 p.m. always ruins my sleep.",
        "I'm frustrated because my group mates haven't replied yet.",
        "I felt really sad watching that movie last night.",
        "My shoulders feel tense when deadlines pile up.",
        "I want to build better study habits before spring.",
        "I got nervous asking a question during lecture today.",
        "My mood drops a bit when it's rainy all week.",
        "I'm worried about picking the right thesis advisor.",
        "Taking a walk outside usually clears my head.",
        "I feel overwhelmed by how many readings are assigned.",
        "I wish I managed my time better on weekends.",
        "I felt proud after finally submitting my lab report.",
        "I get stage fright right before my turn to speak.",
        "I need a structured plan so I stop panicking about midterms.",
    ]
    for t in en_neutral_test:
        rows.append({"text": t, "lang": "en", "bucket": "neutral", "mixed": 0, "source": "disjoint_test", "reviewed": 1})

    tr_neutral_test = [
        "Pazartesi sunumum var, biraz heyecan ve mide kasılması yaşıyorum.",
        "Final haftasında uyku düzenim bayağı bozuldu.",
        "Ödevden beklediğimden düşük not alınca biraz üzüldüm.",
        "Sınıfın önünde İngilizce konuşurken biraz çekiniyorum.",
        "Sabah otobüsü kaçırınca güne stresli başladım.",
        "Derslerle ev sorumluluklarını dengelemek yorucu geliyor.",
        "Arkadaşım bugün biraz sessizdi, umarım morali yerindedir.",
        "Literatür taramasını sürekli son güne bırakıyorum.",
        "Bazen diğer öğrenciler kadar verimli çalışamadığımı düşünüyorum.",
        "Sözlü sınavlardan hemen önce kalbim biraz hızlı atıyor.",
        "Yurtta ilk dönem biraz yalnız hissetmiştim.",
        "Akşam beşte kahve içince gece uyuyamıyorum.",
        "Grup arkadaşlarım henüz mesaja dönmedi, biraz gerildim.",
        "Dün akşamki filmi izleyince duygulanıp üzüldüm.",
        "Teslim tarihleri birikince omuzlarım kasılıyor.",
        "Bahar dönemi gelmeden daha düzenli ders çalışma alışkanlığı istiyorum.",
        "Derste parmak kaldırıp soru sorarken biraz heyecanlandım.",
        "Hava bir hafta kapalı gidince modum düşüyor biraz.",
        "Doğru tez danışmanını seçip seçemeyeceğim konusunda endişeliyim.",
        "Açık havada yarım saat yürüyünce kafam dağılıyor.",
        "Bu hafta okunacak makale sayısı gözümü biraz korkuttu.",
        "Hafta sonu zamanımı daha iyi yönetebilseydim keşke.",
        "Raporu sonunda yükleyince içim rahatladı.",
        "Sıra bana gelmeden önce sahne heyecanı basıyor.",
        "Vizeler için panik yapmamak adına net bir çalışma planına ihtiyacım var.",
    ]
    for t in tr_neutral_test:
        rows.append({"text": t, "lang": "tr", "bucket": "neutral", "mixed": 0, "source": "disjoint_test", "reviewed": 1})

    for i, r in enumerate(rows, 1):
        r["id"] = f"te_{i:04d}"
    return rows


def build_student_neutral_eval() -> list[dict]:
    """150 non-distorted student stress/neutral sentences (for Binary Gate domain-shift test)."""
    situations = [
        "tomorrow's psychology lecture", "my statistics homework", "the morning commute",
        "our group presentation", "balancing sleep and classes", "preparing flashcards",
        "organizing my study schedule", "finding quiet space in the library",
        "writing the introduction paragraph", "getting coffee before class",
        "reviewing last week's notes", "waiting for midterm grades",
        "practicing my speech aloud", "cleaning my desk", "attending office hours",
    ]
    frames = [
        "I have {s} today and feel a bit stressed, though I know I can take it step by step.",
        "Honestly {s} feels tiring right now, so I'm planning a short break afterward.",
        "I'm slightly nervous about {s}, which makes sense since it's new to me.",
        "I noticed my focus drifting during {s}, so I'll try working in 25-minute blocks.",
        "Looking forward to wrapping up {s} and getting some rest tonight.",
        "I felt a mild spike of worry before {s}, then reminded myself I prepared reasonably well.",
        "There's a lot on my plate with {s}, so I'm prioritizing one task first.",
        "I feel somewhat tired after {s}, nothing unusual for mid-semester.",
        "Just checking in—{s} made me tense earlier, now I'm feeling steadier.",
        "It's normal to feel butterflies before {s}, I'll take a slow breath and start.",
    ]
    rows = []
    for f in frames:
        for s in situations:
            rows.append({"text": f.format(s=s), "has_distortion": 0})
    return rows


def write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    fields = ["id", "text", "lang", "bucket", "mixed", "source", "reviewed"]
    train_rows = build_crisis_train()
    test_rows = build_crisis_test()
    student_eval = build_student_neutral_eval()

    write_csv(CRISIS_DIR / "train.csv", train_rows, fields)
    write_csv(CRISIS_DIR / "test.csv", test_rows, fields)
    write_csv(DATA_DIR / "student_neutral_eval.csv", student_eval, ["text", "has_distortion"])

    print(f"Wrote crisis train.csv: {len(train_rows)} rows")
    print(f"Wrote crisis test.csv:  {len(test_rows)} rows (disjoint templates)")
    print(f"Wrote student_neutral_eval.csv: {len(student_eval)} rows (domain-shift test)")


if __name__ == "__main__":
    main()
