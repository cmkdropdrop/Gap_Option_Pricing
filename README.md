# Gap Option Pricing

Dieses Repository vergleicht Bewertungsansaetze fuer Gap-Optionen. Der
fachliche Rahmen steht in [PROJECT_GOAL.md](PROJECT_GOAL.md); die
Implementierung in [`gap_option_pricer.py`](gap_option_pricer.py) enthaelt:

1. analytische Reiner-Rubinstein-/Black-Scholes-Merton-Gap-Formel mit
   historisch geschaetzter Volatilitaet,
2. Cox-Ross-Rubinstein-Binomialbaum mit derselben historisch geschaetzten
   Volatilitaet,
3. einen empirischen historischen Gap-Payoff-Estimator als dritte
   Pricing-Methode.

## Datenbasis

Die primaere lokale Datenbank ist `BTCUSDT_4h_ohlcv.sqlite`. Sie enthaelt
Binance-Spot-4h-OHLCV-Kerzen fuer BTCUSDT. Der Pricer aggregiert diese
4h-Kerzen zu UTC-Tages-Schlusskursen und nutzt Tage mit mindestens sechs
4h-Kerzen.

Im aktuellen lokalen Stand enthaelt die Datenbank 19,174 BTCUSDT-4h-Kerzen von
2017-08-17 04:00 UTC bis 2026-05-20 08:00 UTC. Daraus ergeben sich bei
`--min-hours-per-day 6` genau 3,188 gueltige Tages-Schlusskurse von 2017-08-18
bis 2026-05-19. Die Historie ist damit deutlich laenger als das fruehere
Ein-Jahres-Beispiel. Die 50/50-Backtest-Teilung bedeutet mehrere Jahre Training
und mehrere Jahre Out-of-sample-Backtest.

Elf Kalendertage haben weniger als sechs 4h-Kerzen und werden deshalb nicht als
Tages-Close verwendet; neun davon liegen zwischen erstem und letztem gueltigen
Tages-Close. Der letzte Rohdaten-Zeitstempel liegt in 2026, die Analyse nutzt
also nicht die alte oder unvollstaendige 2019-Datenbasis.

## Mathematischer Ansatz

Die Gap-Option bezieht sich im Basissetup auf einzelne
Close-to-Close-2-Tagesrenditen. Sei \(S_t\) der aus den 4h-Kerzen aggregierte
Tages-Schlusskurs. Fuer das Gap-Fenster \(G=2\) ist die beobachtete
arithmetische Rendite

```math
R_t^{(G)} = \frac{S_t}{S_{t-G}} - 1.
```

Das Basisszenario nutzt eine feste Schwelle

```math
\theta = -10\%.
```

Die folgende Grafik zeigt die BTCUSDT-1-Tagesrenditen aus der lokalen
4h-SQLite-Datenbank als Kontext fuer die Marktbewegungen.

![BTCUSDT 1-Tagesrenditen](docs/daily_returns.png)

Die Gap-Fenster-Renditen entsprechen im Basissetup 2-Tagesrenditen. Rot
markiert sind Fenster, die die feste Schwelle unterschreiten oder erreichen.

![BTCUSDT 2-Tages-Gap-Fenster-Renditen](docs/gap_window_returns.png)

Zum Verkaufszeitpunkt \(i\) ist nur die Historie bis einschliesslich \(S_i\)
bekannt. Die Schwelle ist im Basisszenario fix; optional kann weiterhin ein
historisches Verlustquantil ueber bekannte \(G\)-Tagesrenditen verwendet werden:

```math
\mathcal{C}_i^{(G)} = \{R_t^{(G)}: G \le t \le i\}.
```

Es werden keine zukuenftigen Renditen fuer Schwelle, Volatilitaetsschaetzung
oder empirische Kalibrierung verwendet.

Eine verkaufte Option hat eine Laufzeit von \(M\) Tagen, im Basissetup \(M=7\).
Innerhalb dieser Woche betrachtet der Code die zukuenftigen 2-Tagesfenster

```math
R_{i,j}^{(G)} = \frac{S_{i+j}}{S_{i+j-G}} - 1,
\qquad j=G,\ldots,M.
```

Das erste Gap-Event nach Verkauf ist

```math
\tau_i = \min\{j \in \{G,\ldots,M\}: R_{i,j}^{(G)} \le \theta\}.
```

Existiert kein solches \(j\), tritt kein Gap-Event ein. Der realisierte Payoff
der verkauften Wochenoption ist

```math
H_i =
\begin{cases}
S_{i+\tau_i-G} - S_{i+\tau_i}, & \text{falls ein } \tau_i \text{ existiert},\\
0, & \text{sonst}.
\end{cases}
```

Der Payoff haengt damit nicht von der Wochenendrendite \(S_{i+M}/S_i-1\) ab.
Entscheidend ist, ob eine einzelne 2-Tages-Fensterrendite innerhalb der aktiven
Woche unter oder auf `-10%` faellt. Bei `M=7` und `G=2` gibt es sechs moegliche
Trigger-Fenster.

## Pricing-Methoden

Die drei Methoden verwenden dieselbe fachliche Event- und Payoff-Definition.

1. Die analytische Methode bewertet zuerst einen 2-Tages-Gap-Put mit
   \(K_{\text{payoff}}=S_i\), \(K_{\text{trigger}}=S_i(1+\theta)\) und
   \(\Delta t=G/365\). Die Wochenpraemie wird ueber die moeglichen ersten
   Fenstertrigger aggregiert:

```math
C_i^{\text{ana}}
= C_{G}^{\text{ana}}(S_i,\theta)
\sum_{m=0}^{M-G} b_i^m.
```

Dabei ist

```math
b_i
= e^{-r\Delta t}
\mathbb{E}^{\mathbb{Q}}\left[
\frac{S_{t+\Delta t}}{S_t}
\mathbf{1}_{\{S_{t+\Delta t}/S_t-1>\theta\}}
\right].
```

2. Der CRR-Binomialbaum verwendet dieselbe 2-Tages-Payoff-Struktur und dieselbe
   First-Trigger-Aggregation. Der 2-Tagespreis und der Faktor \(b_i\) werden auf
   dem rekombinierenden CRR-Baum approximiert.

3. Der empirische Ansatz schaetzt den erwarteten Payoff direkt aus historischen
   Fenstern, die zum Zeitpunkt \(i\) bekannt sind. Fuer historische Startpunkte
   \(h\) mit \(h+M \le i\) wird derselbe First-Trigger-Payoff \(H_h(\theta,G)\)
   berechnet und durch den damaligen Startpreis skaliert:

```math
\widehat{C}_{i}^{\text{emp}}
= e^{-rT}S_i
\frac{1}{n_i}
\sum_h
\frac{H_h(\theta,G)}{S_h},
\qquad T=\frac{M}{365}.
```

Der empirische Preis ist dadurch skalierungsneutral und verwendet keine
Verteilungsannahme.

## Historische Volatilitaet

Die modellbasierten Preise verwenden keine Optionsmarktdaten und keine
implizite Volatilitaet. Stattdessen wird \(\sigma\) aus historischen
Tages-Schlusskursen geschaetzt:

```math
r_t = \ln\left(\frac{S_t}{S_{t-1}}\right),
\qquad
\hat{\sigma}
= \operatorname{sd}(r_t)\sqrt{A},
```

wobei \(A\) der Annualisierungsfaktor ist, im Default `365`. Fuer einen
rollierenden Backtest duerfen in dieses Fenster nur Daten eingehen, die zum
jeweiligen Bewertungszeitpunkt bereits verfuegbar gewesen waeren.

## Nutzung

Ohne `--prices` nutzt das Skript die lokale SQLite-Datenbank
`BTCUSDT_4h_ohlcv.sqlite`, aggregiert die 4h-Kerzen zu Tages-Schlusskursen und
berechnet alle drei Pricing-Methoden. Die Projekt-Defaults sind:

- `--db BTCUSDT_4h_ohlcv.sqlite`
- `--interval 4h`
- `--min-hours-per-day 6`
- `--gap-threshold-mode fixed`
- `--gap-threshold -0.10`
- `--gap-window-days 2`
- `--maturity-days 7`
- `--backtest-payoff-mode window-event`

Pricing mit den Defaults:

```bash
python gap_option_pricer.py --r 0 --q 0
```

Rollierender Wochen-Backtest:

```bash
python gap_option_pricer.py --backtest --r 0 --q 0 --out outputs/backtest_trades.csv
```

Das Default-Notional je verkaufter Wochenoption ist `1,000,000 USDT`. Intern
wird dafuer pro Trade die BTC-Menge `1,000,000 / S0` verwendet.

## Binance-Daten laden

Das Script [`download_binance_ohlcv.py`](download_binance_ohlcv.py) laedt per
Default BTCUSDT-4h-Spot-Kerzen der letzten 10 Jahre von Binance und speichert
sie lokal in `BTCUSDT_4h_ohlcv.sqlite`:

```bash
python download_binance_ohlcv.py
```

Die erzeugte SQLite-Datei nutzt die Tabelle `ohlcv` mit den Spalten, die auch
der Pricer erwartet. Lokale SQLite-Datenbanken sind in `.gitignore`
ausgeschlossen.

## Backtest-Ergebnisse

Der aktuelle Backtest wurde mit der lokalen Datenbank
`BTCUSDT_4h_ohlcv.sqlite` ausgefuehrt. Die 4h-Kerzen wurden zu
Tages-Schlusskursen aggregiert.

Parameter:

- Datenzeitraum: 2017-08-18 bis 2026-05-19
- Tages-Schlusskurse: 3,188 gueltige UTC-Tages-Closes
- initiale Kalibrierung: 50% der Tageshistorie; erster Verkauf am
  Split-Zeitpunkt 2022-01-07
- Backtest-Zeitraum: Verkaeufe von 2022-01-07 bis 2026-05-08, letzte
  Optionsfaelligkeit am 2026-05-15
- Anzahl verkaufter Wochenoptionen: 227
- Laufzeit je Option: 7 Tage
- Gap-Beobachtungsfenster: 2 Tage
- Trigger: eine einzelne Close-to-Close-2-Tagesrendite kleiner oder gleich
  `-10%`
- Zinssatz und Dividendenrendite: `r = 0`, `q = 0`
- Notional: `1,000,000 USDT` je verkaufter Wochenoption

Ergebnis:

| Methode | Vereinnahmte Praemie | Realisierte Gap-Zahlung | Verkaeufer-PnL | Durchschnittspraemie | Durchschnittliche modellierte Event-Wahrscheinlichkeit |
|---|---:|---:|---:|---:|---:|
| analytisch | 944,321.03 USDT | 1,071,523.74 USDT | -127,202.70 USDT | 4,160.00 USDT | 0.6250% |
| CRR | 942,840.36 USDT | 1,071,523.74 USDT | -128,683.38 USDT | 4,153.48 USDT | 0.6241% |
| empirisch | 4,077,279.33 USDT | 1,071,523.74 USDT | 3,005,755.59 USDT | 17,961.58 USDT | 13.3810% |

Mit der festen 2d/-10%-Schwelle sind im Backtest-Zeitraum 8 von 227 verkauften
Wochenoptionen ausgeloest worden. Die realisierte Wochen-Event-Haeufigkeit lag
damit bei 3.52%. Die realisierten 2-Tagesverluste in Event-Wochen lagen
zwischen -20.89% und -10.75%; der Median lag bei -11.90%, das Mittel bei
-13.68%.

Stresswochen mit realisiertem Gap-Payoff:

| Verkauf | Fensterstart | Event | 2d-Verlust | Gap-Zahlung | PnL analytisch | PnL CRR | PnL empirisch |
|---|---|---|---:|---:|---:|---:|---:|
| 2022-01-14 | 2022-01-19 | 2022-01-21 | -12.52% | 121,103.22 | -98,842.68 | -99,010.10 | -98,394.18 |
| 2022-02-25 | 2022-03-02 | 2022-03-04 | -10.81% | 120,969.41 | -109,141.22 | -108,918.07 | -98,309.73 |
| 2022-05-06 | 2022-05-07 | 2022-05-09 | -15.21% | 149,833.80 | -139,308.83 | -139,480.06 | -127,697.41 |
| 2022-06-10 | 2022-06-11 | 2022-06-13 | -20.89% | 204,087.53 | -193,915.53 | -193,797.18 | -181,897.27 |
| 2022-08-12 | 2022-08-17 | 2022-08-19 | -10.75% | 102,782.45 | -89,418.42 | -88,796.09 | -80,616.71 |
| 2022-11-04 | 2022-11-06 | 2022-11-08 | -11.28% | 111,513.71 | -100,601.44 | -101,091.60 | -90,002.61 |
| 2024-08-02 | 2024-08-03 | 2024-08-05 | -11.00% | 108,607.50 | -106,461.01 | -106,538.81 | -92,160.51 |
| 2026-01-30 | 2026-02-03 | 2026-02-05 | -16.97% | 152,626.10 | -152,607.32 | -152,606.82 | -138,898.82 |

Die analytische und die CRR-Methode liegen sehr nah beieinander. Im aktuellen
2d/-10%-Setup bleiben sie trotz hoeherer Praemien leicht negativ. Die mittlere
modellierte Event-Wahrscheinlichkeit von rund
0.62% liegt weiter unter der realisierten Wochen-Event-Haeufigkeit von 3.52%.
Der empirische Ansatz nimmt sehr viel mehr Praemie ein und bleibt im Backtest
deutlich positiv, wird aber stark von alten BTC-Marktphasen in der
Trainingshistorie beeinflusst: In der ersten Haelfte der Historie liegen 63
einzelne 2-Tagesrenditen bei oder unter -10%.

Die 50/50-Aufteilung ist fuer den reproduzierbaren Methodenvergleich sinnvoll
dokumentiert, sie ist aber keine Aussage ueber einen optimalen Produktionsfit.
Gerade wegen der langen BTC-Historie sollten Sensitivitaeten fuer andere feste
Schwellen, kuerzere rollierende Trainingsfenster und alternative
Kalibrierfenster ergaenzt werden.

![Backtest-Ergebnisse](docs/backtest_results.png)

Die exportierten Detaildaten liegen lokal unter:

- `outputs/backtest_trades.csv`
- `outputs/backtest_trades_summary.csv`

## Analyse-Prompt

Ein Prompt fuer eine nachgelagerte AI, die alle Analysen erneut und vertieft mit
der neuen Datenbasis ausfuehren soll, liegt in
[`ANALYSIS_PROMPT.md`](ANALYSIS_PROMPT.md).

## Literatur

- Black, F. und Scholes, M. (1973): "The Pricing of Options and Corporate
  Liabilities", *Journal of Political Economy*, 81(3), 637-654.
  https://doi.org/10.1086/260062
- Merton, R. C. (1973): "Theory of Rational Option Pricing", *The Bell Journal
  of Economics and Management Science*, 4(1), 141-183.
  https://doi.org/10.2307/3003143
- Reiner, E. und Rubinstein, M. (1991): "Unscrambling the Binary Code", *Risk*,
  4(9), 75-83.
- Cox, J. C., Ross, S. A. und Rubinstein, M. (1979): "Option Pricing: A
  Simplified Approach", *Journal of Financial Economics*, 7(3), 229-263.
  https://doi.org/10.1016/0304-405X(79)90015-1
- Haug, E. G. (1997/2007): *The Complete Guide to Option Pricing Formulas*,
  McGraw-Hill.
