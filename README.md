## Project layout

```
GCL-MAD/
├── src/
│   ├── main.py                 
│   ├── env_config.py           # load env/<api_model>.env
│   ├── evaluator.py
│   ├── data/                   # dataset loaders (HF snapshot cache)
│   └── model/
│       ├── debate.py           # orchestrator
│       └── utils/              
├── env/                        # API configs (*.env gitignored; use *.env.example)
├── scripts/                    # example shell runners
├── out/                        
├── datasets/                   
├── requirements.txt
└── PIPELINE.md
```

## Requirements

- Python 3.10+

```bash
pip install -r requirements.txt
```

## Configuration (do not commit secrets)

1. Edit `env/<name>.env`:

| Variable | Meaning |
|----------|---------|
| `API_KEY` | API key |
| `API_BASE_URL` | Base URL (OpenAI-compatible) |
| `API_MODEL` | Model id sent to the API |
| `API_MAX_TOKENS` / `API_TEMPERATURE` | Generation hyperparams |
| `HF_ENDPOINT` / `HF_HUB_ENDPOINT` | Optional HF mirror |
| `HF_TOKEN` | Optional HuggingFace token |

`--api_model` selects `env/<api_model>.env` by filename stem (e.g. `--api_model gpt-5-mini`).

## Quick start

```bash
# single sample (debug)
python src/main.py --data gsm8k --data_idx 0 --api_model gpt-5-mini

python src/main.py --data gsm8k --data_size 300 --api_model gpt-5-mini
```
