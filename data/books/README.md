# Книги дебютов для матчей

`tools/engine_test.py` и `tools/spsa.py` по умолчанию играют с
`UHO_Lichess_4852_v1.epd` — книгой Unbalanced Human Openings Стефана Поля
(Stefan Pohl). Это 2 632 036 позиций из партий Lichess с заметным, но не
решающим перевесом одной стороны. Каждая позиция играется парой партий со
сменой цветов, поэтому перевес взаимно компенсируется, а ничьих меньше, чем со
сбалансированными дебютами: на тот же вывод SPRT нужно меньше партий. С этой
книгой сейчас тестируется Stockfish.

Каждый матч берёт из книги свою выборку разных позиций (`--seed`, по умолчанию
одинаковый), поэтому внутри матча дебюты не повторяются. Сама книга в Git не
хранится (175 МБ).

## Источник

- Репозиторий [official-stockfish/books](https://github.com/official-stockfish/books),
  файл `UHO_Lichess_4852_v1.epd.zip` (42 877 788 байт), лицензия CC0 1.0.
- SHA-256 распакованного `UHO_Lichess_4852_v1.epd` (174 889 110 байт):
  `7a7f6470615a69c6cf23d565417701d38732876f480af90d67b42abade35644a`.
- Совпадает с хешем `sri` из `books.json` того же репозитория
  (`sha384-QHAU1P3LurcJr7UTRI7HZCVFsoYBWC3OTsBqZY/FfQA6VQo3MmECWtByB4gVACW5`).

## Установка

```powershell
curl.exe -L -o UHO_Lichess_4852_v1.epd.zip https://raw.githubusercontent.com/official-stockfish/books/master/UHO_Lichess_4852_v1.epd.zip
Expand-Archive UHO_Lichess_4852_v1.epd.zip -DestinationPath data\books
(Get-FileHash data\books\UHO_Lichess_4852_v1.epd).Hash
```

Старая книга `data/openings.txt` (32 семейства по 4 варианта) остаётся для
калибровочных прогонов: `--book data/openings.txt [--split calibration|holdout]`.
