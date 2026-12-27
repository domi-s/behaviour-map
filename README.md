# Behaviour map

Maps how fine-tuning a language model to correct one behaviour changes its other behaviours.

Built for Google Colab. See below:

```
!git clone https://github.com/domi-s/behaviour-map.git
%cd behaviour-map
!pip install -e ".[dev]"
```

## Other commands

| Command | Does |
|---|---|
| `!pytest` | Run the tests |
| `!ruff check . && ruff format --check .` | Lint and check formatting |
| `!python -m behaviour_map.review rows.jsonl review.csv` | Sample scored responses to a CSV for checking the refusal detector by hand |
