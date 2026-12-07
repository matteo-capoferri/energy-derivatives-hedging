# HedgingLab · Copertura del collar Brent

Il progetto esegue il backtest giornaliero di un collar sul Brent. La strategia
del report usa moment matching, smile PCHIP con code piatte e selezione delle
opzioni liquidity-aware con ingresso in cinque sedute. Misura il delta del
collar a volatilità implicita fissa e ribilancia entrambi i future ogni settimana
e nelle date extra individuate dalla soglia nel replay a ingresso immediato.
**PCHIP Normal** è il benchmark storico.

## Esecuzione

Ambiente verificato con Python 3.14.3. Dalla cartella del repository:

```powershell
python -m pip install -r requirements.txt
python main.py
python main.py --help
python -m unittest discover -s tests -v
```

Da VS Code puoi scegliere strategia, pricer, code dello smile, numero di percorsi
NIG e seed NIG nelle cinque voci di `RUN_SETTINGS` in cima a `main.py`. Poi premi
**Run Python File**. Dal terminale, `python main.py --help` mostra anche le
opzioni per i confronti del report.

Il preset iniziale è `"staged-entry"` e salva le operazioni in `output/staged-entry`.
Per il training il codice cerca
`COJ21_COZ22_historical_series.xlsx` e `unpivoted_bid_offer_train_clean.parquet`
nella cartella del repository o nella cartella padre. La serie SOFR di training
è già in `data/SOFR.csv`. Si possono passare `--data-dir` o i percorsi espliciti
`--excel`, `--parquet` e `--sofr`.

Il calendario dei fixing di febbraio 2021 usa `COJ21` fino al 25 febbraio
incluso e `COK21` soltanto venerdì 26 febbraio. Nella configurazione di test
la stessa regola fa passare da `COZ22` a `COF23` il 31 ottobre 2022.

## Confronti del report

| Confronto | Comando |
| --- | --- |
| Strategia finale con ingresso nelle opzioni in cinque sedute | `python main.py` |
| Riferimento con ingresso immediato e soglia pari a 3 volte la media storica | `python main.py --strategy report` |
| Variante sperimentale con ingresso in dieci sedute | `python main.py --strategy staged-entry-10` |
| Benchmark PCHIP Normal storico, con verifica del punteggio | `python main.py --strategy benchmark --verify-benchmark` |
| Ingresso in cinque sedute e future settimanali senza date extra | `python main.py --strategy staged-entry --futures-policy weekly` |
| Selezione Normal con ingresso in cinque sedute | `python main.py --strategy staged-entry --no-liquidity-aware` |
| Monte Carlo con il comparatore Normal | `python main.py --strategy matched-normal --pricing monte-carlo` |
| Code cubiche con ricalibrazione dello strike | `python main.py --smile-extrapolation pchip` |
| Code cubiche con strike piatto, valutate anche sui mark OTC piatti comuni | `python main.py --smile-extrapolation pchip --flat-strike --common-flat-marks` |
| Disattivare l'eccezione di uscita per le quotazioni fuori filtro | `python main.py --no-exit-exception` |
| Sensibilità ai prezzi teorici delle opzioni | `python main.py --mark-audit` |
| Convalida del moment matching a strike invariati | `python main.py --pricing-audit` |
| Greeks del collar da NIG con fallback GBM | `python main.py --strategy nig` |
| Dimensionamento delle opzioni per scenari | `python main.py --strategy scenario` |

I test a cinque e dieci sedute diluiscono i lotti del giorno di apertura.
Il target riflette anche le variazioni di sensibilità dal secondo giorno.
Con il calendario settimanale con soglia, i test usano le date extra del replay
con ingresso immediato e dimensionano i future sul delta effettivamente residuo.

Monte Carlo usa 10.000 percorsi antitetici e seed 42. I parametri sono
modificabili con `--mc-paths` e `--mc-seed`. Per la soglia si può usare
`--extra-delta-multiple`. `--delta-convention` e `--futures-policy`
permettono di cambiare la convenzione di delta e il calendario di un preset.

NIG e scenari sono modalità sperimentali sul calendario corrente. NIG usa
le valutazioni del collar da moment matching e registra per ogni seduta se
ha accettato le sensibilità NIG oppure ha usato il fallback GBM.
La modalità per scenari usa il riferimento Normal con future di maggio giornaliero
e permette di variare `--scenario-penalty`. Il comando storico
`python main.py --liquidity-aware` richiama la variante liquidity-aware
con delta sticky moneyness e future di maggio giornaliero.

## Test riservato

Per eseguire la strategia finale sul periodo riservato dal 6 aprile 2021 al
31 ottobre 2022, fornisci i tre file del test:

```powershell
python main.py --config test --excel TEST.xlsx --parquet TEST.parquet --sofr TEST_SOFR.csv
```

L'Excel contiene il primo future (`COJ21` o `COZ22`), con data, settlement,
bid e ask. Il Parquet contiene l'anagrafica delle opzioni, settlement e bid/ask
dell'opzione e del suo sottostante, oltre ai giorni residui a scadenza. La serie
SOFR deve includere l'osservazione lavorativa precedente all'emissione.
`--final-future-settlements` accetta il cash index ufficiale ICE per futures
ancora aperti dopo l'ultima seduta. Il CSV richiede `ticker`, `last_trade_date`,
`publication_date` e `cash_index`.

## Risultati e report

I replay scrivono `submission.json` e `submission_daily.csv` in una cartella
sotto `output` identificata dalla configurazione. Il riepilogo include i
ribilanciamenti futures effettivi e le riduzioni di opzioni fuori filtro. I
risultati del test hanno cartelle separate. `--output-dir` consente di
scegliere un percorso esplicito.

L'audit confronta settlement e prezzi Black-76 stimati lasciando fuori il ticker
valutato, poi stima la sensibilità del P&L ai mark mancanti con operazioni fisse.
Per il report completo, apri `report/report.tex` e usa in VS Code **Terminale →
Esegui attività → LaTeX: compila report**. Su Windows lo stesso comando è:

```powershell
powershell -NoProfile -File report/build.ps1
```

Il PDF in inglese viene scritto in `report/hedginglab-liquidity-aware.pdf`.
Il sorgente usa il logo e le figure vettoriali in `report/figures`.
