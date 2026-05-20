# Prompt für vollständige Neuanalyse

Du arbeitest im Repository:

`C:\Users\user\Documents\Gap_Option_Pricing`

Deine Aufgabe ist, alle Analysen, Outputs, Diagramme und Dokumentation für den
Gap-Optionen-Methodenvergleich mit der neuen lokalen Datenbasis vollständig neu
zu erstellen.

## Verbindlicher fachlicher Stand

Lies zuerst:

1. `AGENTS.md`
2. `PROJECT_GOAL.md`
3. `README.md`
4. `gap_option_pricer.py`

Die fachliche Referenz ist `PROJECT_GOAL.md`.

## Datenbasis

Nutze ausschließlich die lokale SQLite-Datenbank:

`BTCUSDT_4h_ohlcv.sqlite`

Parameter:

- Symbol: `BTCUSDT`
- Intervall in der DB: `4h`
- Tagesaggregation: UTC-Tages-Schlusskurs aus 4h-Kerzen
- Mindestanzahl 4h-Kerzen pro gültigem Tag: `6`
- Der Datenzeitraum muss bis 2026 reichen. Verwende nicht nur Daten bis 2019.
  Im aktuellen lokalen Stand reichen die 4h-Kerzen bis mindestens
  `2026-05-20` und die aggregierten Tages-Schlusskurse bis mindestens
  `2026-05-19`.
- Keine externen Daten verwenden, außer der Nutzer fordert explizit eine
  Aktualisierung der Binance-Daten über `download_binance_ohlcv.py`.

Prüfe zu Beginn und dokumentiere:

- Anzahl 4h-Kerzen in der DB
- erster und letzter 4h-Zeitstempel
- Anzahl gültiger Tages-Schlusskurse nach Aggregation
- erster und letzter Tages-Schlusskurs
- ob Tage fehlen oder wegen unvollständiger 4h-Kerzen ausgeschlossen werden
- ob der letzte verfügbare Zeitstempel tatsächlich in 2026 liegt. Falls der
  letzte Zeitstempel nur bis 2019 reicht, brich die Analyse ab und melde, dass
  die falsche oder eine unvollständige Datenbank verwendet wird.

## Neues Gap-Setup

Alle Analysen sollen auf folgendes Setup ausgerichtet sein:

- Gap-Beobachtungsfenster: `2` Tage
- Gap-Schwelle: feste Renditeschwelle von `-10%`
- Laufzeit je verkaufter Option: `7` Tage
- Handelsfrequenz: eine verkaufte Option pro Woche
- Notional je verkaufter Option: `1,000,000 USDT`
- Pricing/Backtest ohne Optionsmarktdaten und ohne implizite Volatilität
- Risikofreier Zinssatz und Dividendenrendite im Basisszenario: `r = 0`, `q = 0`

Das Gap-Ereignis ist eingetreten, wenn innerhalb der aktiven Woche eine einzelne
Close-to-Close-2-Tagesrendite kleiner oder gleich `-10%` ist. Es geht nicht um
die kumulierte Wochenrendite.

## Lookahead-Regel

Vermeide strikt Lookahead Bias:

- Für jeden Backtest-Trade dürfen Schwelle, Volatilität und empirische
  Kalibrierfenster nur Daten bis einschließlich Verkaufszeitpunkt verwenden.
- Realisierte Payoffs dürfen erst nach dem jeweiligen Verkaufszeitpunkt geprüft
  werden.
- Keine zukünftigen Renditen in Training, Volatilitätsschätzung, Pricing oder
  Trigger-Kalibrierung verwenden.

## Auszuführende Arbeiten

1. Prüfe den Codepfad mit:

   ```bash
   python gap_option_pricer.py --run-tests
   ```

2. Führe Pricing mit den Defaults aus:

   ```bash
   python gap_option_pricer.py --r 0 --q 0
   ```

3. Führe den rollierenden Backtest aus:

   ```bash
   python gap_option_pricer.py --backtest --r 0 --q 0 --out outputs/backtest_trades.csv
   ```

4. Erzeuge oder aktualisiere alle Ergebnisdateien:

   - `outputs/backtest_trades.csv`
   - `outputs/backtest_trades_summary.csv`
   - `docs/daily_returns.png`
   - `docs/gap_window_returns.png`
   - `docs/backtest_results.png`

5. Aktualisiere `README.md` mit:

   - Datenzeitraum der neuen 4h-Datenbasis
   - Anzahl Tages-Schlusskurse
   - Backtest-Zeitraum
   - Anzahl Trades
   - Parameter `2d/-10%`
   - Ergebnis-Tabelle je Methode
   - kurze Interpretation der Resultate

6. Prüfe, ob `PROJECT_GOAL.md` noch zum Setup passt. Passe es nur an, wenn die
   fachliche Referenz nicht mehr mit dem 4h-DB-Setup oder dem `2d/-10%`-Trigger
   übereinstimmt.

## Analyseanforderungen

Gehe über den Endgewinn hinaus. Berichte mindestens:

- gesamte vereinnahmte Prämie je Methode
- gesamte realisierte Gap-Zahlung
- Verkäufer-PnL je Methode
- durchschnittliche Prämie je Trade
- realisierte Event-Häufigkeit
- durchschnittliche modellierte Event-Wahrscheinlichkeit je Methode
- Verteilung der realisierten 2-Tagesverluste in Event-Wochen
- auffällige Stressphasen und deren Beitrag zum PnL
- Vergleich der analytischen, CRR- und empirischen Methode

Wegen der langen Zeitreihe sollst du zusätzlich prüfen:

- ob die 50/50-Aufteilung sinnvoll dokumentiert ist
- ob die Trainingshistorie sehr alte BTC-Marktphasen enthält, die den
  empirischen Ansatz stark beeinflussen
- ob Sensitivitäten für andere Schwellenwerte oder Trainingsfenster empfohlen
  werden sollten

## Ergebnisstil

Arbeite reproduzierbar und knapp. Nenne alle ausgeführten Kommandos und ob sie
erfolgreich waren. Wenn du Dateien änderst, liste die geänderten Dateien auf.
Wenn ein Ergebnis wegen fehlender Daten, Netzwerkproblemen oder Laufzeit nicht
aktualisiert werden kann, dokumentiere den Grund klar.
