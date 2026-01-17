# LLM Poker Tournament

A system for running No-Limit Texas Hold'em poker tournaments between frontier language models.

Six LLMs compete: GPT-5.2 Pro, Claude Opus 4.5, Grok 4, Gemini 3 Pro, DeepSeek V3.2, and Kimi K2. Each model receives the game state as a prompt and responds with an action and reasoning. All decisions are logged to SQLite for analysis.

## Setup

```bash
# Install dependencies
pip install -r requirements.txt

# Configure API key
cp .env.example .env
# Edit .env and add your OpenRouter API key
```

Get an OpenRouter key at: https://openrouter.ai/keys

## Running Tournaments

```bash
# Run a single tournament
python run_tournament.py

# Run 50 tournaments
python run_tournament.py --count 50

# Run with specific models only
python run_tournament.py --models gpt claude grok

# Quiet mode (less output)
python run_tournament.py -q
```

Available model keys: `gpt`, `claude`, `grok`, `gemini`, `deepseek`, `kimi`

## Analyzing Results

```bash
python analyze_results.py
```

Generates statistics and visualizations from tournament data.

## Project Structure

```
poker-experiment/
├── run_tournament.py      # Main entry point
├── analyze_results.py     # Post-tournament analysis
├── src/
│   ├── engine/            # Poker game logic
│   │   ├── game.py        # Hand management, betting, showdowns
│   │   ├── tournament.py  # Tournament structure, blinds, eliminations
│   │   └── state.py       # Game state representations
│   ├── players/           # LLM player implementations
│   │   ├── base.py        # Base class with retry logic, parsing
│   │   └── openrouter_player.py  # Unified OpenRouter access
│   ├── prompts/           # Prompt templates
│   ├── logging/           # SQLite logging
│   └── analysis/          # Metrics and visualization
├── data/tournaments/      # Tournament logs (SQLite)
└── tests/                 # Unit tests
```

## Configuration

Default tournament settings:
- Starting chips: 10,000
- Blinds: Escalating schedule (50/100 to 750/1500)
- Temperature: 0.4
- Timeout: 30 seconds per decision
- Retries: 3 attempts, then fold

## Models

| Model | Provider | OpenRouter ID |
|-------|----------|---------------|
| GPT-5.2 Pro | OpenAI | `openai/gpt-5.2` |
| Claude Opus 4.5 | Anthropic | `anthropic/claude-opus-4.5` |
| Grok 4 | xAI | `x-ai/grok-4` |
| Gemini 3 Pro | Google | `google/gemini-3-pro-preview` |
| DeepSeek V3.2 | DeepSeek | `deepseek/deepseek-v3.2` |
| Kimi K2 | Moonshot AI | `moonshotai/kimi-k2` |

## Data Collected

Each hand logs:
- Hole cards and community cards
- All actions with bet amounts
- Model reasoning for each decision
- Response latency and token usage
- Final pot and winner

Computed metrics include VPIP, PFR, aggression factor, 3-bet%, continuation bet%, and positional statistics.

## Tests

```bash
pytest tests/
```
