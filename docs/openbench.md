# Zenith и OpenBench

[OpenBench](https://github.com/AndyGrant/OpenBench) — распределённый стенд
для SPRT и SPSA: сайт на Django раздаёт тесты небольшими порциями партий,
клиенты на машинах участников собирают движок из GitHub и играют. Контроль
времени подстраивается под скорость каждой машины по `bench`.

## Что OpenBench требует и как это сделано в Zenith

| Требование | Zenith |
| :--- | :--- |
| Сборка `make -j EXE=<имя> [EVALFILE=<путь>]` в корне репозитория | `Makefile`: сборка под процессор воркера (`-Ctarget-cpu=native`) и PGO через `tools/pgo.sh`, если на воркере есть `llvm-tools`; иначе обычный `cargo build --release --locked`. Копия в `$(EXE)` (`.exe` на Windows) |
| Сеть встраивается при сборке из `EVALFILE` | `EVALFILE` → `ZENITH_NET` → `build.rs` встраивает файл; без него — сеть из `networks/default-net.txt`, если она есть, иначе классическая оценка |
| `./engine bench` печатает узлы и скорость и завершается | Последняя строка `<узлы> nodes <скорость> nps`; глубина по умолчанию 9 (≈2,5 с на одном ядре) |
| Bench детерминирован на любой машине | Один поток, 16 MiB hash, очистка перед каждой позицией; число узлов не зависит от AVX2, `target-cpu` и PGO |
| Bench отражает движок, который играет | `bench` по умолчанию считает встроенной сетью, как UCI; `--eval-file <empty>` — классическая оценка |
| UCI-опции `Threads` и `Hash` | Есть; тест задаёт их явно (`Threads=1 Hash=8`) |
| Чистый выход при закрытии stdin | Да |

Проверено локально (2026-12-20): команды Makefile с `EVALFILE` на сеть v3
дают `evaluation=nnue-v3`; два запуска `bench` дают одно число узлов; разбор
вывода тем же алгоритмом, что `Client/bench.py`, читает узлы и скорость
правильно. Сам GNU make на этой машине не установлен, проверены его команды:
`tools/pgo.sh` с `RUSTFLAGS=-Ctarget-cpu=native` даёт те же узлы `bench`, что
обычная сборка, и тратит на `bench 10` примерно на 13–18 % меньше CPU-времени.

В Git лежат только сеть по умолчанию (v3-long) и v1. Остальные на инстансе
загружают на сервер OpenBench (страница сетей движка), и клиент передаёт путь
к файлу в `EVALFILE`.

## Как попасть на инстанс

- Главный общий инстанс — http://chess.grantnet.us (автор OpenBench, около
  двадцати движков). Просятся через Discord OpenBench
  (https://discord.com/invite/9MVg7fBTpM, канал `#openbench-support`).
  Решение о приёме — за владельцами инстанса.
- Клиенту нужен доступ к исходникам на GitHub: публичный репозиторий или
  токен для приватного.
- Свою машину можно подключить клиентом к любому инстансу, где есть Zenith:
  `python3 client.py -U <логин> -P <пароль> -S <сервер> -T <потоков>`.
  На Windows клиенту нужен `make` (MSYS2/MinGW).

## Черновик конфигурации движка для владельца инстанса

Поля взяты из вики OpenBench (Configuring New Engines); точный формат стоит
сверить с файлами `Engines/*.json` конкретного инстанса. `nps` — скорость
`zenith bench` на эталонной машине инстанса, собранного так же, как собирает
воркер (`make`: native и PGO). Переносимая сборка (`make NATIVE=0`) не требует
AVX2: NNUE выбирает его во время работы.

```json
{
    "private"  : false,
    "nps"      : 400000,
    "base"     : "main",
    "source"   : "https://github.com/Franixx88/Zenith",
    "build"    : {
        "path"      : "",
        "compilers" : ["cargo>=1.97"],
        "cpuflags"  : ["POPCNT"],
        "systems"   : ["Windows", "Linux"]
    },
    "bounds"   : "[0.00, 5.00]",
    "book"     : "UHO_Lichess_4852_v1.epd",
    "win_adj"  : "movecount=3 score=400",
    "draw_adj" : "movenumber=40 movecount=8 score=10",
    "testmodes" : [
        { "id" : "STC", "options" : "Threads=1 Hash=8",  "timecontrol" : "8.0+0.08" },
        { "id" : "LTC", "options" : "Threads=1 Hash=64", "timecontrol" : "40.0+0.4" }
    ],
    "tunemodes" : [
        { "id" : "STC", "options" : "Threads=1 Hash=8",  "timecontrol" : "8.0+0.08" }
    ]
}
```

Для SPSA на OpenBench нужна сборка с параметрами поиска как UCI-опциями
(`--features tune`, см. [spsa.md](spsa.md)); обычный `make` её не включает.
