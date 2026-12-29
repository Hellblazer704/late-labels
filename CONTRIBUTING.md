# Contributing

```
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
ruff check . && ruff format --check . && mypy && pytest
```

- A change to an estimate needs `python bench/evaluate.py dev data` before and after. Do not tune on
  the kept-aside data: it has been scored.
- Say so if a simpler method wins.
- No data files in pull requests. Failing cases are welcome as counts by period and age.
