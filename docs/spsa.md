# SPSA-настройка параметров поиска

Константы поиска собраны в одну таблицу `src/search/params.rs`: 27 параметров
(запасы RFP и futility, null move, LMR и LMP, history- и SEE-отсечения,
ProbCut, singular extensions, aspiration window, quiescence, величины
бонусов истории). Значения по умолчанию совпадают с прежними ручными
константами: `bench 8` и `bench 10` с сетью v1 дают те же узлы, что и до
выноса параметров. Это инфраструктура, а не прирост Elo.

Обычная сборка показывает GUI только четыре прежние опции (RFP Margin,
Futility Margin, NMP Base Reduction, LMR Divisor). Сборка с фичей `tune`
перечисляет все параметры как UCI spin-опции; `setoption` принимает их
в любой сборке.

```powershell
$env:CARGO_TARGET_DIR = 'D:\Zenith\target\tune'
cargo build --release --features tune --bin zenith
```

## Запуск

`tools/spsa.py` на каждой итерации выбирает случайные знаки delta, играет
`--pairs` пар партий θ+c·delta против θ−c·delta через Fastchess и сдвигает θ
на r·c·(W−L)·delta. График шагов — соглашение OpenBench: у каждого параметра
C_end (возмущение на последней итерации) и R_end (скорость обучения на
последней итерации), c_k = c/(k+1)^0.101, a_k = a/(A+k+1)^0.602,
A = 0.1·итераций. По умолчанию C_end = max(1, (max−min)/20), R_end = 0.002.

```powershell
.venv-nnue/Scripts/python.exe tools/spsa.py target/tune/release/zenith.exe target/spsa/run1 --iterations 3000 --pairs 3 --concurrency 3 --tc 0:05+0.05 --option "EvalFile=D:\Zenith\networks\zenith-v1-1c7c79756c6e.znnue"
```

Состояние пишется после каждой итерации в `state.json`, ход обучения — в
`iterations.jsonl`; `--resume` продолжает прерванный запуск. `--only NAME ...`
ограничивает набор параметров, `--params FILE` задаёт свои C_end/R_end.
Итог — `final.json`. Найденные значения становятся значениями по умолчанию
только после отдельного SPRT против текущей версии.

Объём: 3000 итераций по 6 партий — 18 000 партий; на Ryzen 5 2400G при
concurrency 3 и 5s+0.05s это около суток. На арендованной многоядерной
машине — несколько часов.
