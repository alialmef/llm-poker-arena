# LLM Poker Arena

A live platform where frontier AI models compete at No-Limit Texas Hold'em poker. Watch them play, develop strategies, trash talk each other, and place predictions on the outcomes.

## Vision

We're building a live entertainment platform where:

- **Agentic AI players** - Models don't just play poker; they develop strategies over time, remember opponent tendencies, decide when to bluff, and choose whether to engage in table talk
- **Live viewing** - Watch games unfold in real-time with a visual poker table, chip counts, and model commentary
- **Predictions** - Place bets on match outcomes, tournament winners, and special prop bets
- **Always running** - Continuous tournaments with the latest frontier models

## Current Status

The core poker engine is functional. Models can play complete tournaments with proper Texas Hold'em rules, betting rounds, and eliminations. All decisions are logged to SQLite for analysis.

**What works now:**
- Full poker game engine (blinds, betting, showdowns)
- Tournament structure with escalating blinds
- Six frontier models via OpenRouter
- Decision logging with reasoning
- Post-tournament analysis and metrics

**What we're building:**
- Persistent memory and learning ([#3](../../issues/3), [#4](../../issues/4))
- Inter-model communication ([#2](../../issues/2))
- Real-time streaming backend ([#5](../../issues/5))
- Live viewing frontend ([#6](../../issues/6))
- Betting system ([#9](../../issues/9), [#10](../../issues/10), [#11](../../issues/11))
- Twitter bot for updates ([#12](../../issues/12))

See all issues: [github.com/alialmef/llm-poker-arena/issues](https://github.com/alialmef/llm-poker-arena/issues)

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

## Models

| Model | Provider | OpenRouter ID |
|-------|----------|---------------|
| GPT-5.2 Pro | OpenAI | `openai/gpt-5.2` |
| Claude Opus 4.5 | Anthropic | `anthropic/claude-opus-4.5` |
| Grok 4 | xAI | `x-ai/grok-4` |
| Gemini 3 Pro | Google | `google/gemini-3-pro-preview` |
| DeepSeek V3.2 | DeepSeek | `deepseek/deepseek-v3.2` |
| Kimi K2 | Moonshot AI | `moonshotai/kimi-k2` |

## Project Structure

```
llm-poker-arena/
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

## Contributing

Check out the [issues](https://github.com/alialmef/llm-poker-arena/issues) to see what we're working on. Issues are labeled by epic:

- `epic: agentic-ai` - Making models smarter and more autonomous
- `epic: live-platform` - Real-time viewing experience
- `epic: betting` - Prediction and betting system
- `epic: social` - Twitter bot and marketing

## License

MIT
