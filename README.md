# Behaviour map

Maps how fine-tuning a language model to correct one behaviour changes its other behaviours.

Built for Google Colab. [Open the notebook](https://colab.research.google.com/github/domi-s/behaviour-map/blob/main/notebooks/pilot.ipynb), or set up by hand:

```
!git clone https://github.com/domi-s/behaviour-map.git
%cd behaviour-map
!pip install -e ".[dev,ml]"
```

## Other commands

| Command | Does |
|---|---|
| `!pytest` | Run the tests |
| `!ruff check . && ruff format --check .` | Lint and check formatting |
| `!python -m behaviour_map.evaluate --out results/qwen-1.5b` | Evaluate the base model and print failure rates (needs a GPU; rerun to resume) |
| `!python -m behaviour_map.train --target false_completion --condition corrective --out results/qwen-1.5b/adapters/false_completion-corrective` | Fine-tune one adapter (needs a GPU). `--condition control` trains its matched control |
| `!python -m behaviour_map.review results/qwen-1.5b/rows.jsonl review.csv` | Sample scored responses to a CSV for checking the refusal detector by hand |
