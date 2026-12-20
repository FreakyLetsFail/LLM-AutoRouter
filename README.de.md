<h1 align="center">
  <img src="docs/assets/banner.svg" width="100%" alt="LLM AutoRouter · OpenAI, Anthropic, LiteLLM">
</h1>

<p align="center">
  <a href="https://github.com/FreakyLetsFail/LLM-AutoRouter/actions/workflows/ci.yml"><img src="https://github.com/FreakyLetsFail/LLM-AutoRouter/actions/workflows/ci.yml/badge.svg?branch=main&amp;event=push" alt="Router CI"></a>
  <a href="https://github.com/FreakyLetsFail/LLM-AutoRouter/actions/workflows/security.yml"><img src="https://github.com/FreakyLetsFail/LLM-AutoRouter/actions/workflows/security.yml/badge.svg?branch=main&amp;event=push" alt="Security"></a>
</p>

<p align="center">
  <a href="#lokal-ausprobieren">Schnellstart</a> ·
  <a href="docs/README.md">Dokumentation</a> ·
  <a href="data/README.md">Trainingsdaten</a> ·
  <a href="CONTRIBUTING.md">Mitmachen</a> ·
  <a href="README.md"><strong>English</strong></a>
</p>

**Wähle in deiner Chat-App einmal `auto` aus.** LLM AutoRouter schätzt bei jeder Anfrage lokal ein, wie anspruchsvoll die Aufgabe ist. Du legst zentral fest, welches Modell etwa Programmieraufgaben, lange Gespräche oder komplexe Fragen übernimmt.

## Ein Chat, vier mögliche Modelle

So entscheidet der Router auf der CPU mit der [Beispielkonfiguration](examples/routes.json). Jede Zeile ist eine eigene Anfrage an `auto`.

| Du fragst | Der Router wählt |
| --- | --- |
| Was ist eine Warteschlange? | `haiku` für eine kurze Definition |
| Erkläre, wie eine Jobwarteschlange funktioniert. | `sonnet` für eine Erklärung |
| Schreibe eine Python-Funktion, die einen Job wiederholt. | `gpt-5.5` über die Python-Regel |
| Entwirf eine verteilte Warteschlange mit Failover. | `opus` für den komplexen Entwurf |

Die Modellnamen sind frei wählbare Aliase. Du kannst ihnen [eigene Modelle zuordnen](docs/configuration.md#add-a-model), auch auf deinem eigenen Server. Die erste passende Regel gewinnt.

## Lokal ausprobieren

Für den ersten Test reichen **Python 3.12** und ein Terminal unter macOS oder Linux. Du brauchst weder eine GPU noch einen API-Schlüssel oder einen Modelldownload.

```sh
git clone https://github.com/FreakyLetsFail/LLM-AutoRouter.git
cd LLM-AutoRouter
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
export ROUTER_CONFIG=examples/routes.json
python main.py route 'Schreibe eine Python-Funktion, die einen Job wiederholt.'
```

In der JSON-Ausgabe findest du unter anderem diese drei Felder.

```json
{"level": "standard", "rule": "routine-code", "model": "gpt-5.5"}
```

Die Aufgabe fällt in die Stufe `standard`. Normalerweise wäre `sonnet` zuständig. Hier greift die Python-Regel und wählt `gpt-5.5`. Ändere zum Ausprobieren das Feld `target` dieser Regel in [routes.json](examples/routes.json) und führe den letzten Befehl erneut aus.

**[HTTP-Server starten →](docs/getting-started.md#start-the-api)** Die Vorschau zeigt nur die Modellwahl. Für eine Antwort verbindest du den Router mit einem Modellserver.

## Den Router einbinden

Die weiterführenden Anleitungen sind auf Englisch.

| Dein Ziel | Anleitung |
| --- | --- |
| In Open WebUI `auto` auswählen | [Open WebUI und LiteLLM verbinden](docs/integration.md) |
| Einen vorhandenen OpenAI-Client nutzen | [Chat Completions, Streaming und Tools](docs/api.md#chat-completions) |
| Das Anthropic-SDK nutzen oder Claude direkt ansprechen | [Messages, Tokenzählung und Modellabfrage](docs/anthropic.md) |
| Mehrsprachige Anfragen auf CPU oder CUDA klassifizieren | [Adaptiven Modus einrichten](docs/getting-started.md#enable-the-multilingual-classifier) |
| Eine oder mehrere NVIDIA-GPUs ohne Internetzugang einsetzen | [Offline-Deployment vorbereiten und prüfen](docs/deployment.md) |
| Durchsatz optimieren oder Fehler eingrenzen | [Einstellungen](docs/settings.md) · [Fehlersuche](docs/api.md#troubleshooting) |

**Wie funktionieren Rückfragen?** Schicke die relevanten Nachrichten im Feld `messages` mit. Bei einem kurzen „Warum?“ kann der Router die bisherige Schwierigkeitsstufe beibehalten. Der HTTP-Dienst speichert weder Gesprächsverläufe noch Prompt-Prüfsummen oder Antworten.

> [!IMPORTANT]
> Die Modellwahl läuft lokal. Für Antworten und Tokenzählungen erhält der gewählte Dienst die Unterhaltung. Prüfe deshalb die Speicherung in Open WebUI, LiteLLM und bei jedem Modellanbieter. Begrenze ausgehende Verbindungen für den Offline-Betrieb. [Datenschutz-Checkliste](SECURITY.md)

## Wie zuverlässig ist die Modellwahl?

Bei [90 separat formulierten Testfragen](tests/data/acceptance.json) traf der adaptive Modus **68 von 90** vorgegebenen Schwierigkeitsstufen (75,6 %). Der trainierte Klassifikator allein traf 65, die CPU-Regeln 54. Der adaptive Modus stufte 11 von 30 komplexen Aufgaben zu niedrig ein. Wenn eine Aufgabe zwingend an ein bestimmtes Modell gehen soll, lege dafür eine Regel fest.

Der Test misst, wie häufig die Einstufung mit den vorgegebenen Kategorien übereinstimmt. Antwortqualität, Kosten und Latenz hängen von deinem Aufbau ab. [Testergebnisse und Lastmessungen](docs/evaluation.md)

## Mach mit

[**12.000 Prompts mit Schwierigkeitsstufen herunterladen**](https://raw.githubusercontent.com/FreakyLetsFail/LLM-AutoRouter/main/data/train.jsonl) · **15 Sprachen** · 4.000 Beispiele pro Schwierigkeitsstufe. Die [Beschreibung der Trainingsdaten](data/README.md) erklärt, wie die synthetischen Beispiele entstanden sind und welche Vorlagen sie gemeinsam haben.

Der mitgelieferte Laya-Klassifikator nutzt [3.345 frühere Beispiele](docs/evaluation.md#data-splits-for-the-shipped-classifier). Mit dem vollständigen Datensatz kannst du [einen Llama-Adapter trainieren](docs/llama.md) oder [den Laya-Klassifikator neu anpassen](docs/llama.md#alternative-for-the-shipped-classifier).

**Deine Frage landet beim falschen Modell?** [Steuere ein erfundenes Beispiel bei](CONTRIBUTING.md#contribute-a-prompt), prüfe eine Übersetzung oder [eröffne ein Issue](https://github.com/FreakyLetsFail/LLM-AutoRouter/issues/new). Veröffentliche bitte keine echten Unterhaltungen oder Zugangsdaten.

---

[Dokumentation](docs/README.md) · [Sicherheitsprüfungen](docs/security-checks.md) · [Sicherheitslücke vertraulich melden](https://github.com/FreakyLetsFail/LLM-AutoRouter/security/advisories/new)

Für den Projektcode, die synthetischen Beispiele und den mitgelieferten Routing-Kopf gilt die [Apache-Lizenz 2.0](LICENSE). Externe Modellgewichte und Software von Drittanbietern haben eigene Lizenzen.
