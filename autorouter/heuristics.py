"""Small, offline, deterministic routing baseline.

Cues for English, German, Spanish, French, Portuguese, Italian, Dutch, Polish,
Turkish, Russian, Arabic, Hindi, Chinese, Japanese and Korean. These are
language *hints*, not a full language identifier or a translation model.
Intent features are pooled, so identifying the language is never a prerequisite
for routing code-switched prompts. Scores are normalized preferences, not
calibrated probabilities. No prompts are cached.
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import NamedTuple


class _Language(NamedTuple):
    hints: str
    transform: str  # bounded extraction, formatting, arithmetic
    general: str  # explanation, composition, routine programming
    design: str  # synthesis or analysis, often but not always difficult


# Use whole words for space-separated languages. Keep accents in the source,
# and accept both accented and plain Latin input when matching.
_LEXICON = {
    "en": _Language(
        "the this that is are and for from in of to with what where who when how why"
        " which only please can you my hello hi thanks yes no more continue again it these put now order",
        "translate summarize summarise extract calculate compute convert format sort"
        " classify correct spell count uppercase lowercase capitalize transcribe deduplicate alphabetize alphabetise",
        "explain write create help compare brainstorm tell show give teach draft"
        " describe debug implement generate suggest plan make fix build",
        "design architect develop diagnose analyze analyse optimize optimise audit investigate",
    ),
    "de": _Language(
        "der die das ein eine einen einem und auf zu aus in mit für von ist was wer wie"
        " warum wo wann nur bitte kannst du mir hallo danke ja nein weiter nochmal es viele welcher welche",
        "übersetze übersetzen übersetz uebersetze uebersetzen uebersetz fasse zusammenfassen extrahiere berechne rechne"
        " wandle konvertiere formatiere sortiere klassifiziere korrigiere zähle transkribiere entferne ordne",
        "erkläre erklär erklaere erklaer erläutere schreibe schreib erstelle hilf vergleiche zeige"
        " zeig gib erzähle beschreibe implementiere generiere plane mache mach baue",
        "entwirf entwickle analysiere optimiere untersuche diagnostiziere konzipiere",
    ),
    "es": _Language(
        "el la los las un una y que en con de del al para es cómo qué cuál quién"
        " dónde cuándo por favor puedes hola gracias sí continúa más también",
        "traduce traducir resume resumir extrae calcula convierte ordena clasifica"
        " corrige transcribe elimina formatea",
        "cuenta explica explícame escribe crea ayuda compara muestra dame describe redacta"
        " implementa genera haz",
        "diseña desarrolla analiza optimiza investiga diagnostica",
    ),
    "fr": _Language(
        "un une le la les des du et avec de est pour dans en comment pourquoi où"
        " qui quand quel quelle vous peux tu bonjour merci oui non encore plus continue",
        "traduis traduire traduisez résume résumer résumez extrais calcule convertis"
        " trie classe corrige compte transcris supprime",
        "explique expliquez écris écrivez crée compare montre donne décris rédige"
        " propose implémente génère fais raconte",
        "conçois concevoir concevez développe analyse optimise étudie diagnostique",
    ),
    "pt": _Language(
        "o os as um uma e que com de do da em para é como qual quem onde quando"
        " por favor você pode olá obrigado sim não mais também",
        "traduza traduzir resuma extraia calcule converta ordene classifique"
        " corrija remova transcreva formate",
        "conte explique escreva crie ajude compare mostre descreva redija implemente"
        " gere faça sugira ensine",
        "projete desenvolva analise otimize investigue diagnostique",
    ),
    "it": _Language(
        "il lo gli le la un una al con di del e è per in come che cosa quale chi quando"
        " dove perché puoi favore ciao grazie sì no ancora anche metti",
        "traduci riassumi estrai calcola converti ordina classifica correggi conta trascrivi elimina",
        "spiega spiegami scrivi crea aiuta confronta mostra dammi descrivi"
        " implementa genera suggerisci fai",
        "progetta sviluppa analizza ottimizza indaga diagnostica",
    ),
    "nl": _Language(
        "het de een en met van voor in uit is wat hoe waar wie waarom kun je"
        " alsjeblieft hallo dank bedankt ja nee verder meer ook zet hoeveel",
        "vertaal vat bereken extraheer converteer sorteer classificeer corrigeer tel verwijder",
        "leg schrijf maak help vergelijk toon geef vertel beschrijf implementeer genereer bouw",
        "ontwerp ontwikkel analyseer optimaliseer onderzoek diagnosticeer",
    ),
    "pl": _Language(
        "jak jaki jaka kto kiedy gdzie dlaczego jest co czy z do i w po dla"
        " proszę możesz mi cześć dziękuję tak nie ile dalej więcej",
        "przetłumacz tłumacz streść podsumuj wyodrębnij oblicz przelicz zamień"
        " posortuj sklasyfikuj popraw policz usuń",
        "wyjaśnij napisz utwórz pomóż porównaj pokaż opisz zaimplementuj wygeneruj zaproponuj zrób",
        "zaprojektuj opracuj przeanalizuj zoptymalizuj zbadaj zdiagnozuj",
    ),
    "tr": _Language(
        "bir bu şu ve ile için nasıl nedir ne zaman neden kim hangi lütfen"
        " misin merhaba teşekkürler evet hayır devam daha kaç",
        "çevir özetle çıkar hesapla dönüştür sırala sınıflandır düzelt say",
        "açıkla yaz oluştur yardım karşılaştır göster anlat uygula üret öner yap",
        "tasarla geliştir incele çözümle iyileştir araştır",
    ),
    "ru": _Language(
        "и в на для с из это как что кто когда где почему пожалуйста привет"
        " спасибо да нет сколько дальше ещё",
        "переведи переведите перевести резюмируй сократи извлеки вычисли посчитай"
        " преобразуй отсортируй удали классифицируй исправь",
        "объясни объясните напиши напишите создай помоги сравни покажи расскажи опиши"
        " реализуй предложи",
        "спроектируй спроектируйте разработай проанализируй оптимизируй исследуй",
    ),
    "ar": _Language(
        "من في إلى على هو هي ما كم كيف متى لماذا أين هل هذا فضلك مرحبا شكرا نعم لا",
        "ترجم لخص استخرج احسب حول صنف رتب صحح",
        "اشرح اكتب أنشئ قارن ساعدني اعرض صف اقترح",
        "صمم طور حلل حسن افحص",
    ),
    "hi": _Language(
        "में और है का की के को से यह कितनी कितने कितना क्या कैसे क्यों कौन कहाँ कब कृपया नमस्ते हाँ नहीं",
        "अनुवाद सारांश निकालें गणना बदलें गिनें वर्गीकृत",
        "समझाओ समझाएं समझाइए लिखो लिखिए लिखें बनाएं बताओ बताइए तुलना मदद",
        "डिज़ाइन डिजाइन विश्लेषण अनुकूलित विकसित",
    ),
}

# These languages frequently attach particles/suffixes directly to the verb.
_SUBSTRINGS = {
    "zh": _Language(
        "[一-鿿]",
        "翻译 翻譯 总结 總結 摘要 提取 计算 計算 转换 轉換 排序 排列 分类 分類 纠正 统计",
        "解释 解釋 说明 說明 写 寫 创建 建立 比较 比較 帮助 实现 生成 建议 告诉",
        "设计 設計 开发 開發 分析 优化 優化 诊断 研究",
    ),
    "ja": _Language(
        "[ぁ-ヿ]",
        "翻訳 訳し 訳す 要約 抽出 計算 変換 並べ替 分類 修正",
        "説明 解説 書い 作成 比較 教え 実装 提案",
        "設計 開発 分析 最適化 診断 調査",
    ),
    "ko": _Language(
        "[가-힣]",
        "번역 요약 추출 뽑아 계산 변환 정렬 분류 수정",
        "설명 작성 만들 비교 알려 구현 제안",
        "설계 개발 분석 최적화 진단 조사",
    ),
}

_LATIN = str.maketrans(
    "àáâãäåçćèéêëęğìíîïıłńñòóôõöśşùúûüýźż",
    "aaaaaacceeeeegiiiiilnnooooossuuuuyzz",
)
_WORDS = re.compile(r"[\w\u0900-\u0963\u064b-\u065f]+")
# Check kana before shared Han characters.
_SCRIPTS = tuple(
    (lang, re.compile(_SUBSTRINGS[lang].hints)) for lang in ("ja", "ko", "zh")
)


def _normalize(text: str) -> str:
    if text.isascii():
        return text.lower()
    return (
        unicodedata.normalize("NFKC", text)
        .casefold()
        .replace("i\u0307", "i")
        .translate(_LATIN)
    )


def _index() -> dict[str, set[str]]:
    index: dict[str, set[str]] = {}
    for lang, lexicon in _LEXICON.items():
        for word in _normalize(" ".join(lexicon)).split():
            index.setdefault(word, set()).add(lang)
    return index


_LANGUAGES = _index()


# Retain verbs on either side of quoted payloads, including verb-final
# instructions. A colon between digits is often part of a time or ratio.
_PAYLOAD = re.compile(r'"[^"\n]*"|“[^“”\n]*”|«[^«»\n]*»|「[^「」\n]*」|„[^„“\n]*“')
_ADDRESS = re.compile(r"[\w.+-]{1,100}@[\w.-]+")
_SEPARATOR = re.compile(r"(?<!\d):|:(?!\d)|\n|```")


def _instruction(text: str) -> str:
    unquoted = _PAYLOAD.sub(" ", text).strip() or text
    head = _SEPARATOR.split(unquoted, maxsplit=1)[0].strip()
    return _ADDRESS.sub(" ", head) if "@" in head else head


def detect_language(prompt: str) -> str:
    """Identify the instruction first, so a quoted payload rarely dominates."""
    head = _instruction(_normalize(prompt[:1024]).strip())
    for lang, script in _SCRIPTS:
        if script.search(head):
            return lang
    votes: Counter[str] = Counter()
    for pos, word in enumerate(_WORDS.findall(head)[:48]):
        matches = _LANGUAGES.get(word)
        if matches:
            weight = (3 if pos < 2 else 1) / len(matches)
            for lang in matches:
                votes[lang] += weight
    if not votes:
        return "und"
    ranked = votes.most_common(2)
    if len(ranked) == 2 and ranked[0][1] == ranked[1][1]:
        return "und"
    return ranked[0][0]


# Require either a standalone fragment or an explicit link to previous turns.
# A short unrelated question (including a yes/no question) resets context.
_FRAGMENTS = set(
    _normalize("""
yes no why how more continue again elaborate expand shorter longer simplify examples
ja nein warum wieso weshalb weiter mehr nochmal kürzer länger ausführlicher einfacher beispiele
sí continúa sigue más ejemplos oui non pourquoi continue encore développe exemples
sim não continue mais exemplos sì perché continua ancora esempi
nee waarom verder voorbeelden tak nie dlaczego dalej kontynuuj więcej
evet hayır neden devam да нет почему продолжай дальше ещё подробнее
نعم لا لماذا تابع المزيد أكمل हाँ नहीं क्यों आगे
继续 为什么 再来 详细点 举例 はい いいえ なぜ 続けて もっと 네 아니요 왜 계속
""").split()
)
_REFERENCES = set(
    _normalize("""
those them previous above same
dasselbe damit dazu darüber daran daraus darauf dafür davon hierzu vorherige obige
eso esto anterior mismo hazlo ça cela précédent même
isso isto anterior mesmo questo quello precedente stesso
hetzelfde daarmee daarover vorige tego samo tym poprzedni bunu aynı önceki
это этом этого этим того же предыдущий ذلك السابق इसे वही पिछले
""").split()
)
_LEADS = tuple(
    _normalize(lead) + " "
    for lead in (
        "and",
        "expand on",
        "what about",
        "how about",
        "now do",
        "now add",
        "go on",
        "tell me more",
        "in more detail",
        "one more",
        "try again",
        "yes",
        "no",
        "und",
        "mit beispiel",
        "bitte mit",
        "was ist mit",
        "wie sieht es mit",
        "mach weiter",
        "mach das",
        "mach es",
        "wie genau",
        "warum genau",
        "mehr dazu",
        "was noch",
        "auf deutsch",
        "auf englisch",
        "now in",
        "erkläre das",
        "erklär das",
        "noch mal",
        "noch einmal",
        "noch mehr",
        "ja",
        "nein",
        "y",
        "qué pasa con",
        "más detalles",
        "et",
        "qu en est il",
        "e",
        "en",
        "hoe zit het met",
        "a co z",
        "peki",
        "а как",
        "и",
        "что насчёт",
        "وماذا عن",
        "और",
        "जारी रखें",
    )
)


def is_followup(prompt: str) -> bool:
    """Recognize brief continuations without retaining any conversation state."""
    if len(prompt) > 320:
        return False
    normalized = _normalize(prompt)
    if _SEPARATOR.search(normalized.strip()):
        return False  # an inline payload is usually self-contained
    words = _WORDS.findall(_PAYLOAD.sub(" ", normalized))
    if not words or len(words) > 32:
        return False
    text = " ".join(words)
    if (text + " ").startswith(_LEADS) or _REFERENCES.intersection(words):
        return True
    if len(words) <= 10 and {"it", "that", "this"}.intersection(words[:5]):
        return True
    if len(words) <= 6 and any(w in _FRAGMENTS for w in words):
        # "Why is ice cold?" starts a topic, "why please?" does not.
        filler = {
            "can",
            "could",
            "you",
            "do",
            "that",
            "please",
            "bitte",
            "noch",
            "mal",
            "go",
            "por",
            "favor",
            "s",
            "il",
            "vous",
            "plait",
        }
        if all(w in _FRAGMENTS or w in filler for w in words):
            return True
    return text.startswith(
        (
            "继续",
            "再说",
            "那",
            "还有",
            "上面",
            "これを",
            "それ",
            "続け",
            "もっと",
            "では",
            "계속",
            "그것",
            "이걸",
            "더 자세",
        )
    )


def _terms(field: str) -> set[str]:
    return set(
        _normalize(" ".join(getattr(row, field) for row in _LEXICON.values())).split()
    )


_TRANSFORM = _terms("transform")
_GENERAL = _terms("general")
_DESIGN = _terms("design")
# Bare nouns such as "account", "count", "sort" or "format" are
# unreliable on their own. Keep distinct indicators for a requested output
# form, a short operation on supplied data and an explicit "only" instruction.
_OUTPUT = set(
    _normalize("""
only just solely nur ausschließlich solo únicamente seulement uniquement apenas solamente
alleen uitsluitend tylko sadece только فقط केवल सिर्फ
""").split()
)
_RETURN = set(
    _normalize("""
return give show list output gib gebe nenne zeige da dame devuelve donne donnez indique
mostre dê dammi restituisci geef toon podaj zwróć ver göster покажи верни укажи أعطني اذكر बताओ
""").split()
)
_FORMAT = set(
    _normalize("""
alphabetical alphabetically chronological lowercase uppercase ascending descending
singular plural binary hexadecimal alphabetisch chronologisch aufsteigend absteigend
einzahl mehrzahl alphabetique pluriel singulier plurale singolare alfabético cronológico
alfabetisch meervoud duplikaty duplikate duplicates doublons duplicados дубликаты
""").split()
)
_NUMERALS = set(
    _normalize("""
roman römischen romains romanos romani romeinse rzymskimi римскими двоичной
""").split()
)
_FIELDS = set(
    _normalize("""
number value date name address postcode code digit total result answer word
zahl wert datum name adresse code summe ergebnis antwort wort
número valor fecha nombre endereço resultado respuesta código
nombre valeur date nom adresse chiffre résultat réponse mot
getal waarde naam adres antwoord resultaat liczba wynik kod
число значение дата сумма ответ رقم اسم تاريخ उत्तर संख्या
""").split()
)
_EXPLAIN = set(
    _normalize("""
explain describe erkläre erklär explica explique spiega leg wyjaśnij açıkla
объясни расскажи اشرح समझाओ
""").split()
)
_QUANTITIES = {
    "cuantos",
    "cuantas",
    "quantos",
    "quantas",
    "palabras",
    "palavras",
    "letras",
}
_ENGINEERING = set(
    _normalize("""
build implement debug fix refactor deploy trace
baue implementiere behebe programmiere
implementa construye construisez implémente implemente implementeer zaimplementuj uygula
реализуй نفذ लागू
""").split()
)
_LOOKUP = tuple(
    _normalize(q) + " "
    for q in (
        "what is",
        "what s",
        "who is",
        "who was",
        "where is",
        "when was",
        "how many",
        "was ist",
        "wer ist",
        "wo ist",
        "wann wurde",
        "wie viel",
        "wie viele",
        "wie lange",
        "wie hoch",
        "wieviel",
        "qué es",
        "quién es",
        "cuánto es",
        "cuántos",
        "cuántas",
        "combien",
        "quel est",
        "quelle est",
        "qui est",
        "o que é",
        "quem é",
        "qual é",
        "quantos",
        "quanti",
        "qual è",
        "cos è",
        "chi è",
        "wat is",
        "wie is",
        "hoeveel",
        "ile",
        "co to jest",
        "kim jest",
        "что такое",
        "кто такой",
        "сколько",
        "كم",
        "ما هو",
        "ما هي",
        "من هو",
    )
)
_ARITHMETIC = re.compile(r"[\d\s+*/%.,()\-×÷=^?]+")
# Look for *independent* demands. A dozen references to a single technical
# subject should not count as a dozen different constraints.
_COMPLEXITY = tuple(
    _normalize(group).split("|")
    for group in (
        "architect|arquitect|arquitet|architett|architekt|migrat|microservic|迁移|架构|アーキテクチャ|아키텍처|معماري|архитект",
        "distribu|verteil|réparti|rozprosz|dağıtık|распредел|موزع|वितरित|分布式|分散|분산|multi-region|multi-tenant|multi-node|mandanten",
        "security|sicherheit|seguridad|sécurité|segurança|sicurezza|threat|bedrohung|zero trust|安全|безопас|أمن|보안",
        "concurren|parallel|async|thread|deadlock|race condition|nebenläufig|synchronis|synchroniz|并发|競合|동시성",
        "fault|failover|rollback|recovery|resilien|ausfall|fehlertoler|wiederherstell|pannes|fallos|故障|障害|отказ|장애",
        "consisten|konsisten|idempoten|invariant|integrit|transaction|transaktion|cohérence|一致性|トランザクション",
        "latenc|latenz|throughput|scalab|skalier|performance|rendimiento|débit|延迟|吞吐|拡張|성능",
        "trade-off|tradeoff|zielkonflikt|compromis|guarantee|garanti|constraint|unter berücksichtigung|abwäg|o(n|权衡",
        "statisti|stochast|mathemat|algorithm|komplexität|complexity|probabili|asymptot|算法|复杂度|アルゴリズム|알고리즘|복잡도|алгоритм|خوارزمي|गणित",
        "optimizat|optimisat|optimierun|optimizac|otimizaç|ottimizzaz|optymalizac|оптимизац|minimiz|maximiz|最適化|优化|최적화|अनुकूलन",
        "uncertain|unsicher|incertid|incerte|inzeker|onzeker|неопредел|不確実|不确定|불확실|不確定|अनिश्चित",
        "causal|kausal|hypoth|robust|confound|sensitivity|counterfactual|причин|因果|偏差|인과|فرضيات|परिकल्पना",
        "restriç|restricc|contrainte|nebenbeding|randbeding|vincol|огранич|قيود|सीमा|容量|制約|제약",
    )
)
_COMPUTATION = re.compile(
    r"complexity|komplexitat|integral|eigenvalue|derivative|differential|matrix|matri[cz]|determinant"
)
_PROOF = re.compile(
    _normalize(
        r"\b(prove|disprove|beweise|widerlege|démontre|demuestra|dimostra|udowodnij|докажи|أثبت|kanıtla)\b"
        r"|证明|証明|증명|सिद्ध|formal verification|rigorous proof|formalen beweis"
    )
)


def _scores(mini: float, general: float, opus: float) -> dict[str, float]:
    total = mini + general + opus
    return {"mini": mini / total, "chatgpt5.6": general / total, "opus": opus / total}


def classify(prompt: str) -> dict[str, float]:
    """Estimate a tier from intent, constraints and task structure in bounded time."""
    # Skip quoted material for intent, especially in extraction/translation.
    # Bound work for long pasted documents and code blocks.
    text = _normalize(prompt[:4096]).strip()
    head = _instruction(text)
    words = _WORDS.findall(head)
    tokens = set(words)
    simple = bool(_TRANSFORM.intersection(tokens))
    general = bool(_GENERAL.intersection(tokens))
    design = bool(_DESIGN.intersection(tokens))
    length = len(text)
    for lang, script in _SCRIPTS:
        if script.search(head):
            # One CJK character often encodes a word or syllable.
            length += len(script.findall(head))
            lex = _SUBSTRINGS[lang]
            simple |= any(w in head for w in lex.transform.split())
            general |= any(w in head for w in lex.general.split())
            design |= any(w in head for w in lex.design.split())
            break
    if _ARITHMETIC.fullmatch(head) and any(c.isdigit() for c in head):
        return _scores(92, 7, 1)
    # "Give only the date" is extraction. "Write only the code" is
    # programming. Avoid treating every output restriction as a simple task.
    only = bool(tokens & _OUTPUT)
    returning = bool(tokens & _RETURN)
    if only and returning and tokens & _FIELDS:
        simple = True
    if only and returning and not tokens & (_GENERAL - _RETURN):
        general = False
    if _PROOF.search(head):
        return _scores(2, 16, 82)
    if len(head) <= 120 and not (design or tokens & _ENGINEERING):
        numeral = tokens & _NUMERALS and any(c.isdigit() for c in head)
        if (tokens & _FORMAT and not general) or (numeral and not tokens & _EXPLAIN):
            return _scores(73, 24, 3)
        # Spanish/Portuguese forms for counting can also mean telling a story.
        if words and words[0] in {"cuenta", "conte"} and tokens & _QUANTITIES:
            return _scores(75, 22, 3)
    computation = _COMPUTATION.search(head)
    if (
        simple
        and (len(head) <= 155 or _TRANSFORM.intersection(words[:3]))
        and not (design or general or computation)
    ):
        return _scores(88, 11, 1)
    # Design/debug requests often supply constraints below the opening instruction.
    features = sum(any(term in text for term in group) for group in _COMPLEXITY)
    if design and (features or length >= 140):
        return _scores(2, 22, 76 + 10 * features)
    if features and tokens & _ENGINEERING:
        return _scores(3, 30, 67 + 8 * features)
    if (features >= 2 and length >= 105) or (features and length >= 170):
        return _scores(3, 31, 66 + 8 * features)
    if (
        length <= 92
        and not (general or design or features or computation)
        and (
            " ".join(words).startswith(_LOOKUP)
            or any(
                x in head
                for x in (
                    "是什么",
                    "是多少",
                    "是谁",
                    "多少",
                    "は何",
                    "いくつ",
                    "누구",
                    "얼마",
                    "क्या है",
                    "कितन",
                    "nedir",
                    "kaç",
                )
            )
        )
    ):
        return _scores(72, 26, 2)
    if design or features >= 2 or computation:
        return _scores(5, 53, 42)
    if length >= 640 and (text.count("\n") >= 10 or text.count("?") >= 3):
        return _scores(5, 39, 56)
    if general:
        return _scores(11, 78, 11)
    # With no clear signal, present a close distribution for policy fallback.
    return _scores(31, 46, 23)
