# ml-books-digest

![Perfect score? Check for leakage](docs/cover.png)

Конспект пяти открытых книг по программированию, аналитике и машинному обучению и проверка их ключевых советов кодом.

## Структура
- `BOOKS_DIGEST.md` — конспект: что взять из каждой книги, чек-лист проекта, результаты проверки, ограничения, источники.
- `check_book_advice.py` — два воспроизводимых эксперимента:
  1. одна разбивка train/validation против 10-fold кросс-валидации (ISL, гл. 5);
  2. утечка при отборе признаков до кросс-валидации (ESL, разд. 7.10.2).
- `requirements.txt` — закреплённые версии библиотек.

## Результаты
| Эксперимент | Результат |
|---|---|
| MSE на Auto, одна разбивка (100 разбивок), квадратичная модель | от 14,42 до 24,15 |
| То же, 10-fold CV (20 повторов) | 19,24 ± 0,09 |
| Отбор признаков на шуме до CV | accuracy 1,00 (ложный результат) |
| Отбор признаков внутри Pipeline | accuracy 0,44 ± 0,10 (честно, ~50%) |

## Запуск
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
git clone --depth 1 https://github.com/intro-stat-learning/ISLP_labs /home/user/intro-stat-learning/islp_labs
.venv/bin/python check_book_advice.py
```
Путь к `Auto.csv` задан константой `AUTO_CSV` в скрипте — поменяйте его, если клонировали данные в другое место.
