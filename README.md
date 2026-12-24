# lemonade_llm

A Python wrapper around AMD's **Lemonade SDK** and `lemonade-server-dev` CLI for running local LLMs on AMD hardware (CPU, GPU, NPU, and hybrid recipes). It provides Pydantic-validated configuration loading, batch prompt processing from CSV/JSON files, CLI wrappers for model and server management, and a scraper to refresh the local Lemonade model catalog.

---

## Project Structure

```text
lemonade_llm/
├── lemonade_api.py            # Main LemonadeApi class (compatibility check, model loading, batch generation)
├── lemonade_cli.py            # Subprocess wrapper for the lemonade-server-dev CLI
├── prompt_loader.py           # Loads batch prompts from .csv or .json files
├── config_manager.py          # Pydantic UserConfig schema and validation rules
├── pydantic_config_loader.py  # Multi-format config loader (.py, .json, .yaml, .yml, .toml)
├── pydantic_examples.py       # Reference examples for Pydantic configuration patterns
├── huggingface.py             # Hugging Face helper for model path lookup and genai_config.json loading
├── huggingface_cli.py         # Variant of HuggingFace helper integrated with LemonadeCLI
├── update_lemonade_models.py  # Scrapes Lemonade Server model docs into JSON
├── config/
│   ├── config.py              # Active configuration file used by lemonade_api.py
│   ├── lemonade_config.json   # Lemonade JSON configuration
│   ├── lemonade_models.json   # Model metadata (config copy)
│   └── model_config.json      # Local ONNX model directory and filename mappings
├── models/
│   ├── lemonade_models.json         # Primary model catalog read by LemonadeApi (GGUF, FLM, Hybrid, NPU)
│   ├── update_lemonade_models.json  # Additional model catalog snapshot
│   └── update_lemonade_models.py    # Secondary copy of the model scraper
├── prompts/
│   └── test_prompts.csv       # Sample prompt CSV
└── legacy/                    # Earlier monolithic scripts (lemonade_llm.py, openai_api.py)
```

---

## Prerequisites & AMD Ryzen AI Setup

AMD updates its drivers and software frequently—always check the official documentation for the latest versions.

- **Ryzen AI Installation Instructions:** https://ryzenai.docs.amd.com/en/latest/inst.html
- **Lemonade SDK Server Interface:** https://ryzenai.docs.amd.com/en/latest/llm/server_interface.html
- **High-Level Python Instructions:** https://ryzenai.docs.amd.com/en/latest/llm/high_level_python.html

### System Requirements
- **Visual Studio 2022 Community** with the *Desktop development with C++* workload
- **Miniforge** (its path must be added to the system `PATH` variable)
- **AMD NPU Driver** version `32.0.203.280` or newer

### Environment Setup
1. Download and install the **NPU driver** (`32.0.203.280` or newer).
2. *(Optional)* Download and run the **Ryzen AI Software installer** to create the Conda environment used with Lemonade.
3. *(Optional)* Apply the **Ryzen AI 1.6.0 Patch** (updates `onnx_custom_ops.dll` in the Ryzen AI installation).
4. Follow the [High-Level Python instructions](https://ryzenai.docs.amd.com/en/latest/llm/high_level_python.html) to set up and verify your Conda environment.
5. Inside the Conda environment, install the Lemonade backend for your target mode:
   ```bash
   lemonade-install --ryzenai [npu|hybrid|unified]
   ```
   Choose one of `npu`, `hybrid`, or `unified`.

### Python Dependencies
Alongside the Lemonade SDK (`lemonade`), the scripts in this repo import:
- `pydantic` and `pydantic-settings`
- `pandas`
- `huggingface-hub`
- `openai`
- `charset-normalizer`
- `requests`, `beautifulsoup4`, and `lxml` (for `update_lemonade_models.py`)
- `pyyaml` *(optional, for YAML configs)*

---

## Configuration

`LoadConfig` (`pydantic_config_loader.py`) supports `.py`, `.json`, `.yaml`, `.yml`, and `.toml` config files and validates all values against `UserConfig` (`config_manager.py`).

### Key `UserConfig` Fields (`config/config.py`)

| Field | Type | Validation / Notes |
| --- | --- | --- |
| `MODEL_NAME` | `str` | Must match an entry in `models/lemonade_models.json` and `lemonade-server-dev list` |
| `PROMPT_FILE_PATH` | `str \| PathLike` | Input `.csv` or `.json` prompt file |
| `OUTPUT_FILE_PATH` | `str \| PathLike` | Destination file where JSON responses are written |
| `TEMPERATURE` | `float` | `0 <= TEMPERATURE <= 2` |
| `TOP_P` | `float` | `0 <= TOP_P <= 1` |
| `REPETITION_PENALTY` | `float` | `>= 1` |
| `DO_SAMPLE` | `bool` | Enable/disable sampling |
| `EARLY_STOPPING` | `bool` | Stop generation early |
| `NO_REPEAT_NGRAM_SIZE` | `int` | `>= 0` (validated by `validate_ngram_size`) |
| `NUM_BEAMS` | `int` | `> 0` |
| `PAST_PRESENT_SHARE_BUFFER` | `float` | KV cache buffer setting |
| `MIN_LENGTH` | `int` | `> 0` (if set) |
| `MAX_NEW_TOKENS` | `int` | `> 0` |
| `MAX_LENGTH` | `int` | `> 0` and `>= MIN_LENGTH` |

---

## Usage

### 1. Run Batch Inference (`LemonadeApi`)

```python
from lemonade_api import LemonadeApi

api = LemonadeApi("C:/Users/debra/lemonade_llm/config/config.py")

# Inspect compatible hardware recipes on the current machine
recipes = api.get_compatible_recipes()

# Format prompts, load model, generate responses, and write JSON output
responses = api.generate_response()
```

Or run directly from the repo root:
```bash
python lemonade_api.py
```

### 2. Manage Models & Server (`LemonadeCLI`)

`lemonade_cli.py` wraps `lemonade-server-dev` subprocess commands (`serve`, `status`, `stop`, `list`, `pull`, `delete`, `run`):

```python
from lemonade_cli import LemonadeCLI

cli = LemonadeCLI()

print(cli.all_server_models())          # List all available server models
print(cli.downloaded_server_models)     # List downloaded models only
cli.pull_model("Llama-3.1-8B-Instruct-Hybrid")
cli.serve()                             # Start server
print(cli.server_running)               # Check server status
cli.stop_server()                       # Stop server
```

### 3. Prompt File Format (`PromptLoader`)

`prompt_loader.py` accepts `.csv` (with automatic encoding detection via `charset-normalizer`) or `.json` files:

- **CSV:** columns `prompt` and `system_instruction`
  ```csv
  prompt,system_instruction
  What is the capital of France,You are a geography assistant. You provide users with capitals of countries.
  ```
- **JSON:** a dictionary or list of dictionaries containing `prompt` and `system_instruction` keys

Prompts are formatted as:
```text
[START SYSTEM MESSAGE] {system} [END SYSTEM MESSAGE] [START USER PROMPT] {user} [END USER PROMPT] [START ASSISTANT RESPONSE]
```

### 4. Update the Model Catalog

```bash
python update_lemonade_models.py
```

This scrapes `https://lemonade-server.ai/docs/server/server_models/` and extracts model categories, checkpoints, recipes, labels, and sizes (GB).

---

## Implementation Notes

A few current code details to keep in mind when running the scripts as-is:
- **Prompt column name:** `prompts/test_prompts.csv` uses the header `system_instructions` (plural), while `LemonadeApi.format_prompt()` reads `system_instruction` (singular).
- **Scraper output path:** `update_lemonade_models.py` writes to `models/lemonade_models_test.json`, whereas `LemonadeApi` reads from `./models/lemonade_models.json`.
- **Output format:** `LemonadeApi.write_response()` always writes JSON (`json.dump`), even if `OUTPUT_FILE_PATH` in `config/config.py` ends in `.csv`.
- **Default config path:** Running `lemonade_api.py` as `__main__` points to the hardcoded path `C:/Users/debra/lemonade_llm/config/config.py`.
