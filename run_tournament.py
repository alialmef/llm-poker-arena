#!/usr/bin/env python3
"""
LLM Poker Tournament Runner

Run a poker tournament between LLM models.

Usage:
    python run_tournament.py                    # Run 1 tournament
    python run_tournament.py --count 50         # Run 50 tournaments
    python run_tournament.py --models gpt claude # Run with specific models
"""
import argparse
import asyncio
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

from src.engine.state import PlayerState, GameState, Action, Street
from src.engine.tournament import Tournament, TournamentResult
from src.players import (
    BaseLLMPlayer,
    create_gpt_player,
    create_claude_player,
    create_grok_player,
    create_gemini_player,
    create_deepseek_player,
    create_kimi_player,
)
from src.logging.logger import TournamentLogger


# Load environment variables
load_dotenv()


# Player factory (uses OpenRouter)
def create_player(model_key: str) -> BaseLLMPlayer:
    """Create a player instance based on model key."""
    factories = {
        "gpt": create_gpt_player,
        "claude": create_claude_player,
        "grok": create_grok_player,
        "gemini": create_gemini_player,
        "deepseek": create_deepseek_player,
        "kimi": create_kimi_player,
    }

    if model_key not in factories:
        raise ValueError(f"Unknown model: {model_key}. Available: {list(factories.keys())}")

    return factories[model_key]()


class TournamentRunner:
    """
    Runs poker tournaments between LLM players.
    """

    def __init__(
        self,
        players: list[BaseLLMPlayer],
        db_path: str = "data/tournaments/poker.db",
        verbose: bool = True,
        live_mode: bool = False,
    ):
        self.llm_players = {p.player_id: p for p in players}
        self.logger = TournamentLogger(db_path)
        self.verbose = verbose
        self.live_mode = live_mode
        self._player_states = []  # Track for chip counts
        self._current_street = None  # Track for street display

    def _print(self, message: str):
        """Print if verbose mode is on."""
        if self.verbose:
            print(message)

    def _print_chip_stacks(self):
        """Print current chip stacks for all players."""
        if not self.live_mode or not self._player_states:
            return

        print("\n  ┌" + "─" * 40 + "┐")
        print("  │ CHIP STACKS" + " " * 28 + "│")
        print("  ├" + "─" * 40 + "┤")

        # Sort by stack size
        sorted_players = sorted(self._player_states, key=lambda p: p.stack, reverse=True)
        for p in sorted_players:
            if p.stack > 0:
                bar_len = min(20, p.stack // 500)
                bar = "█" * bar_len
                print(f"  │ {p.name:<18} ${p.stack:>6,} {bar:<14}│")
            else:
                print(f"  │ {p.name:<18} {'OUT':>7} {'':14}│")

        print("  └" + "─" * 40 + "┘\n")

    def _format_cards(self, cards: list[str]) -> str:
        """Format cards with suit symbols."""
        suit_symbols = {'h': '♥', 'd': '♦', 'c': '♣', 's': '♠'}
        formatted = []
        for card in cards:
            if len(card) >= 2:
                rank, suit = card[:-1], card[-1]
                formatted.append(f"{rank}{suit_symbols.get(suit, suit)}")
            else:
                formatted.append(card)
        return " ".join(formatted)

    def _print_street(self, game_state: GameState):
        """Print the current street and community cards."""
        if not self.live_mode:
            return

        street = game_state.street
        if street == self._current_street:
            return  # No change

        self._current_street = street
        cards = game_state.community_cards

        if street == Street.PREFLOP:
            print("\n  ╔═══════════════════════════════════════╗")
            print("  ║            [PRE-FLOP]                 ║")
            print("  ╚═══════════════════════════════════════╝")
        elif street == Street.FLOP:
            card_str = self._format_cards(cards[:3])
            print(f"\n  ╔═══════════════════════════════════════╗")
            print(f"  ║  [FLOP]  {card_str:<29}║")
            print(f"  ╚═══════════════════════════════════════╝")
        elif street == Street.TURN:
            flop_str = self._format_cards(cards[:3])
            turn_str = self._format_cards([cards[3]])
            print(f"\n  ╔═══════════════════════════════════════╗")
            print(f"  ║  [TURN]  {flop_str} │ {turn_str:<17}║")
            print(f"  ╚═══════════════════════════════════════╝")
        elif street == Street.RIVER:
            flop_str = self._format_cards(cards[:3])
            turn_str = self._format_cards([cards[3]])
            river_str = self._format_cards([cards[4]])
            print(f"\n  ╔═══════════════════════════════════════╗")
            print(f"  ║  [RIVER] {flop_str} │ {turn_str} │ {river_str:<9}║")
            print(f"  ╚═══════════════════════════════════════╝")

    async def _get_action(
        self,
        game_state: GameState,
        player_state: PlayerState,
    ) -> Action:
        """Get action from LLM player."""
        # Print street if changed
        self._print_street(game_state)

        llm_player = self.llm_players.get(player_state.player_id)

        if not llm_player:
            # Fallback - shouldn't happen
            return Action(
                player_id=player_state.player_id,
                player_name=player_state.name,
                action_type=ActionType.FOLD,
                reasoning="(No LLM player found)",
            )

        # Get action from LLM
        player_action = await llm_player.get_action(game_state, player_state)

        # Log the action
        self.logger.log_action(player_action, game_state.street)

        if self.verbose:
            action = player_action.action

            if self.live_mode:
                # Format hole cards
                hole_cards = ""
                if player_state.hole_cards:
                    hole_cards = self._format_cards(player_state.hole_cards)

                # Full output with hole cards and reasoning
                print(f"\n  ▶ {action.player_name}  [{hole_cards}]")
                print(f"    Action: {action.action_type.value.upper()}", end="")
                if action.amount > 0:
                    print(f" ${action.amount:,}")
                else:
                    print()
                print(f"    Reasoning: {action.reasoning}")
                print(f"    [Latency: {player_action.latency_ms:.0f}ms | Tokens: {player_action.tokens_used}]")
            else:
                # Compact output
                print(f"  {action.player_name}: {action.action_type.value}", end="")
                if action.amount > 0:
                    print(f" ${action.amount}", end="")
                print(f" ({action.reasoning[:50]}...)" if len(action.reasoning) > 50 else f" ({action.reasoning})")

        return player_action.action

    async def run_tournament(
        self,
        tournament_id: str = None,
    ) -> TournamentResult:
        """Run a single tournament."""
        tournament_id = tournament_id or f"t_{uuid.uuid4().hex[:8]}"

        self._print(f"\n{'='*60}")
        self._print(f"Starting Tournament: {tournament_id}")
        self._print(f"{'='*60}")

        # Create player states
        player_states = [
            PlayerState(
                player_id=p.player_id,
                name=p.name,
                stack=10000,
                seat=i,
            )
            for i, p in enumerate(self.llm_players.values())
        ]
        self._player_states = player_states  # Store for chip tracking

        self._print(f"Players: {', '.join(p.name for p in player_states)}")
        if self.live_mode:
            self._print_chip_stacks()

        # Create tournament
        tournament = Tournament(
            tournament_id=tournament_id,
            players=player_states,
        )

        # Set up callbacks
        async def on_hand_start(hand_num: int, state: GameState):
            self._current_street = None  # Reset street tracker
            self._print(f"\n--- Hand {hand_num} ---")
            self._print(f"Blinds: ${state.small_blind}/${state.big_blind}")
            self.logger.start_hand(hand_num, state)

        async def on_hand_end(result):
            winner_names = [
                next(p.name for p in player_states if p.player_id == wid)
                for wid in result.winners
            ]
            self._print(f"Winner(s): {', '.join(winner_names)} - Pot: ${result.pot}")
            self.logger.end_hand(result)
            if self.live_mode:
                self._print_chip_stacks()

        async def on_elimination(player: PlayerState, hand_num: int):
            self._print(f"*** {player.name} ELIMINATED on hand {hand_num} ***")

        async def on_level_change(level):
            self._print(f"\n*** LEVEL UP: Blinds now ${level.small_blind}/${level.big_blind} ***\n")

        tournament.on_hand_start = on_hand_start
        tournament.on_hand_end = on_hand_end
        tournament.on_elimination = on_elimination
        tournament.on_level_change = on_level_change

        # Log tournament start
        self.logger.start_tournament(
            tournament_id=tournament_id,
            players=player_states,
            config={
                "starting_chips": 10000,
                "models": list(self.llm_players.keys()),
            }
        )

        # Run tournament
        result = await tournament.run(self._get_action)

        # Collect player stats
        player_stats = {pid: p.stats for pid, p in self.llm_players.items()}

        # Log tournament end
        self.logger.end_tournament(
            winner_id=result.winner_id,
            winner_name=result.winner_name,
            total_hands=result.total_hands,
            player_stats=player_stats,
            final_standings=result.final_standings,
        )

        self._print(f"\n{'='*60}")
        self._print(f"Tournament Complete!")
        self._print(f"Winner: {result.winner_name}")
        self._print(f"Total Hands: {result.total_hands}")
        self._print(f"{'='*60}")

        # Print final standings
        self._print("\nFinal Standings:")
        for player_id, name, position in result.final_standings:
            self._print(f"  {position}. {name}")

        return result

    async def run_multiple(
        self,
        count: int = 50,
        start_from: int = 1,
    ) -> list[TournamentResult]:
        """Run multiple tournaments."""
        results = []

        for i in range(start_from, start_from + count):
            tournament_id = f"tournament_{i:04d}"
            self._print(f"\n\n{'#'*60}")
            self._print(f"# Tournament {i} of {start_from + count - 1}")
            self._print(f"{'#'*60}")

            result = await self.run_tournament(tournament_id)
            results.append(result)

            # Print running tally
            wins = {}
            for r in results:
                wins[r.winner_name] = wins.get(r.winner_name, 0) + 1

            self._print("\nRunning Tally:")
            for name, win_count in sorted(wins.items(), key=lambda x: -x[1]):
                self._print(f"  {name}: {win_count} wins ({100*win_count/len(results):.1f}%)")

        return results


def main():
    parser = argparse.ArgumentParser(description="Run LLM Poker Tournament")
    parser.add_argument(
        "--count", "-n",
        type=int,
        default=1,
        help="Number of tournaments to run (default: 1)"
    )
    parser.add_argument(
        "--models", "-m",
        nargs="+",
        default=["gpt", "claude", "grok", "gemini", "deepseek", "kimi"],
        help="Models to include (default: gpt claude grok gemini deepseek kimi)"
    )
    parser.add_argument(
        "--db",
        default="data/tournaments/poker.db",
        help="Database path (default: data/tournaments/poker.db)"
    )
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Reduce output verbosity"
    )
    parser.add_argument(
        "--start-from",
        type=int,
        default=1,
        help="Starting tournament number (for resuming)"
    )
    parser.add_argument(
        "--live", "-l",
        action="store_true",
        help="Live mode: show full reasoning and chip counts after each hand"
    )

    args = parser.parse_args()

    # Create players
    print(f"Loading models: {args.models}")
    players = [create_player(m) for m in args.models]
    print(f"Players ready: {[p.name for p in players]}")

    # Create runner
    runner = TournamentRunner(
        players=players,
        db_path=args.db,
        verbose=not args.quiet,
        live_mode=args.live,
    )

    # Run
    if args.count == 1:
        asyncio.run(runner.run_tournament())
    else:
        asyncio.run(runner.run_multiple(count=args.count, start_from=args.start_from))


if __name__ == "__main__":
    # Import ActionType here to avoid circular import in factory
    from src.engine.state import ActionType
    main()
