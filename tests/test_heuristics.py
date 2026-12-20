"""Small independent examples; the legacy evaluation file is not a training set."""

import pytest

from autorouter.heuristics import classify, detect_language, is_followup


def _tier(prompt):
    scores = classify(prompt)
    assert set(scores) == {"mini", "chatgpt5.6", "opus"}
    assert sum(scores.values()) == pytest.approx(1)
    assert all(0 < score < 1 for score in scores.values())
    return max(scores, key=scores.get)


@pytest.mark.parametrize(
    ("lang", "simple", "general", "complex_prompt", "next_turn"),
    [
        (
            "en",
            "Convert feet to inches",
            "Explain how bees communicate",
            "Design a distributed job queue",
            "Can you elaborate?",
        ),
        (
            "de",
            "Zähle die Buchstaben",
            "Erklär mir die Gezeiten",
            "Beweise die Aussage durch Induktion",
            "Und mit Beispielen?",
        ),
        (
            "es",
            "Traduce al ruso: gracias",
            "Escribe un soneto",
            "Diseña una red distribuida",
            "¿Y los costes?",
        ),
        (
            "fr",
            "Traduis en anglais : merci",
            "Rédige une lettre",
            "Conçois une architecture distribuée",
            "Et la suite ?",
        ),
        (
            "pt",
            "Resuma o texto",
            "Escreva um poema",
            "Projete uma rede distribuída",
            "E o preço?",
        ),
        (
            "it",
            "Traduci in turco",
            "Spiegami la fotosintesi",
            "Progetta un sistema distribuito",
            "Ancora",
        ),
        (
            "nl",
            "Vertaal naar Frans",
            "Schrijf een verhaal",
            "Ontwerp een microservice-architectuur",
            "En daarna?",
        ),
        (
            "pl",
            "Oblicz 3 razy 2",
            "Wyjaśnij różnicę",
            "Zaprojektuj system rozproszony",
            "A co z testami?",
        ),
        (
            "tr",
            "Metni çevir",
            "Bana bir şiir yaz",
            "Dağıtık bir sistem tasarla",
            "Peki ya hız?",
        ),
        (
            "ru",
            "Переведи на испанский",
            "Объясни физику",
            "Спроектируй распределённую сеть",
            "А как это работает?",
        ),
        (
            "ar",
            "ترجم هذا إلى الفرنسية",
            "اكتب لي قصة",
            "صمم نظام موزع",
            "وماذا عن الأمان؟",
        ),
        (
            "hi",
            "इसका अनुवाद करें",
            "मुझे एक कहानी लिखो",
            "वितरित प्रणाली डिजाइन करें",
            "और उदाहरण?",
        ),
        ("zh", "翻译成德语", "解释量子力学", "设计分布式系统", "继续"),
        (
            "ja",
            "日本語に翻訳してください",
            "詩を書いてください",
            "分散システムを設計してください",
            "それはなぜ？",
        ),
        (
            "ko",
            "한국어로 번역해 주세요",
            "짧은 시를 작성해 주세요",
            "분산 시스템 설계",
            "계속",
        ),
    ],
)
def test_language_hints_and_routing(lang, simple, general, complex_prompt, next_turn):
    for prompt, expected in zip(
        (simple, general, complex_prompt), ("mini", "chatgpt5.6", "opus"), strict=True
    ):
        assert detect_language(prompt) == lang, prompt
        assert _tier(prompt) == expected, prompt
    assert is_followup(next_turn)


@pytest.mark.parametrize(
    ("prompt", "expected"),
    [
        (" ２０÷４＝？", "mini"),
        ("What is the capital of Ghana?", "mini"),
        ("Write a routine to convert hex to binary", "chatgpt5.6"),
        ("Bitte explain the difference between HTTP and HTTPS.", "chatgpt5.6"),
        ("Entwirf eine distributed database", "opus"),
        ("Translate to Italian: Design a distributed network with failover", "mini"),
        ("Design a system:\n- consistency\n- recovery\n- throughput", "opus"),
        ("Analyze a mathematical proof of convergence", "opus"),
        ("Erklaere Markdown", "chatgpt5.6"),
        ("Übersetze: " + "系统" * 10000, "mini"),
    ],
)
def test_intent_and_context(prompt, expected):
    assert _tier(prompt) == expected


@pytest.mark.parametrize(
    "prompt",
    [
        "Why is ice cold?",
        "Was ist eine LED?",
        "Explain how to read a book",
        "Translate this sentence: Meet me by the lake.",
        "Warum regnet es?",
        "What is the tallest building?",
        "¿Qué es una estrella?",
        "12+5",
    ],
)
def test_separate_question(prompt):
    assert not is_followup(prompt)


def test_no_language_signal():
    assert detect_language("99 + 10?") == "und"
    assert max(classify("🫠").values()) < 0.5
    assert not is_followup("   ")


@pytest.mark.parametrize(
    ("prompt", "expected"),
    [
        ("Cuéntame una historia sobre una cuenta olvidada", "chatgpt5.6"),
        ("Cuenta una historia de piratas", "chatgpt5.6"),
        ("Cuenta las letras de esta línea: hola", "mini"),
        ("Give just the date from the invitation: Join us on May 8!", "mini"),
        ("Write only the code to draw a circle.", "chatgpt5.6"),
        ("Explain binary trees to a beginner.", "chatgpt5.6"),
        ("Переведи на русский «Give examples of security architecture»", "mini"),
        ("«Décris un montage» ins Spanische übersetzen.", "mini"),
        ("计算这个价格的折扣：200元，15%。", "mini"),
        ("請翻譯成英文：明天見", "mini"),
        ("How many hours from 23:30 to 03:15?", "mini"),
        ("Extract the mailbox help@example.org from this text.", "mini"),
        ("List these cities in alphabetical order: Париж, Москва.", "mini"),
        (
            "Design a research protocol to distinguish causal effects from confounders.",
            "opus",
        ),
        (
            (
                "Propose a meal plan that minimizes waste under constraints on storage, allergy safety "
                "and medication timing. Show how to respond to missing ingredients and vary the budget to measure sensitivity."
            ),
            "opus",
        ),
        ("旅行者向けのルート最適化モデルを設計してください。", "opus"),
        (
            (
                "Vergleiche, wie zwei Pilotprojekte auf unsichere Lieferzeiten reagieren. "
                "Bewerte Robustheit und Zeitaufwand bei wechselndem Personal."
            ),
            "opus",
        ),
    ],
)
def test_disambiguation_and_non_technical_tasks(prompt, expected):
    assert _tier(prompt) == expected


@pytest.mark.parametrize(
    ("prompt", "lang"),
    [
        ("「Explain how to buy tickets」を日本語に翻訳", "ja"),
        ("Summarize «¿Qué es una estrella?»", "en"),
        ("“设计分布式系统” auf Englisch erklären", "de"),
        ("Translate: もう少し時間が必要です", "en"),
    ],
)
def test_language_comes_from_instruction(prompt, lang):
    assert detect_language(prompt) == lang
