"""
Tournament manager for LLM poker tournament.
Handles blind levels, eliminations, and multi-hand play.
"""
import asyncio
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, Callable, Awaitable

from .state import PlayerState, GameState, Action, HandResult
from .game import PokerGame


@dataclass
class BlindLevel:
    """A single blind level."""
    level: int
    small_blind: int
    big_blind: int


@dataclass
class TournamentResult:
    """Final tournament result."""
    tournament_id: str
    start_time: datetime
    end_time: datetime
    total_hands: int
    final_standings: list[tuple[str, str, int]]  # (player_id, name, finishing_position)
    winner_id: str
    winner_name: str


@dataclass
class Tournament:
    """
    Manages a complete poker tournament.
    """
    tournament_id: str
    players: list[PlayerState]
    starting_chips: int = 10000
    hands_per_level: int = 20

    # Blind schedule
    blind_schedule: list[BlindLevel] = field(default_factory=lambda: [
        BlindLevel(1, 50, 100),
        BlindLevel(2, 75, 150),
        BlindLevel(3, 100, 200),
        BlindLevel(4, 150, 300),
        BlindLevel(5, 200, 400),
        BlindLevel(6, 300, 600),
        BlindLevel(7, 400, 800),
        BlindLevel(8, 500, 1000),
        BlindLevel(9, 750, 1500),
    ])

    # State
    hand_number: int = 0
    button_seat: int = 0
    current_level: int = 1
    elimination_order: list[tuple[str, str, int]] = field(default_factory=list)  # (id, name, hand_eliminated)
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None

    # Callbacks
    on_hand_start: Optional[Callable[[int, GameState], Awaitable[None]]] = None
    on_hand_end: Optional[Callable[[HandResult], Awaitable[None]]] = None
    on_elimination: Optional[Callable[[PlayerState, int], Awaitable[None]]] = None
    on_level_change: Optional[Callable[[BlindLevel], Awaitable[None]]] = None

    def __post_init__(self):
        # Initialize player stacks
        for i, player in enumerate(self.players):
            player.stack = self.starting_chips
            player.seat = i
            player.is_active = True

    def get_blinds(self) -> tuple[int, int]:
        """Get current blind amounts."""
        level_idx = min(self.current_level - 1, len(self.blind_schedule) - 1)
        level = self.blind_schedule[level_idx]
        return level.small_blind, level.big_blind

    def get_active_players(self) -> list[PlayerState]:
        """Get players still in the tournament."""
        return [p for p in self.players if p.is_active and p.stack > 0]

    def advance_button(self):
        """Move the button to the next active player."""
        active = self.get_active_players()
        if len(active) < 2:
            return

        current_btn_idx = next(
            (i for i, p in enumerate(active) if p.seat == self.button_seat),
            0
        )
        next_idx = (current_btn_idx + 1) % len(active)
        self.button_seat = active[next_idx].seat

    def check_level_change(self):
        """Check if we should advance to next blind level."""
        expected_level = (self.hand_number - 1) // self.hands_per_level + 1
        if expected_level > self.current_level:
            self.current_level = min(expected_level, len(self.blind_schedule))

    def check_eliminations(self) -> list[PlayerState]:
        """Check for and process eliminations. Returns eliminated players."""
        eliminated = []
        for player in self.players:
            if player.is_active and player.stack <= 0:
                player.is_active = False
                self.elimination_order.append((player.player_id, player.name, self.hand_number))
                eliminated.append(player)
        return eliminated

    def is_complete(self) -> bool:
        """Check if tournament is complete (one player remaining)."""
        active = self.get_active_players()
        return len(active) <= 1

    def get_winner(self) -> Optional[PlayerState]:
        """Get the tournament winner."""
        active = self.get_active_players()
        if len(active) == 1:
            return active[0]
        return None

    def get_standings(self) -> list[tuple[str, str, int]]:
        """Get current standings (eliminated in reverse order, then active by chips)."""
        standings = []

        # Active players sorted by chips (most = 1st place if tournament ended now)
        active = sorted(self.get_active_players(), key=lambda p: p.stack, reverse=True)
        for i, player in enumerate(active):
            standings.append((player.player_id, player.name, i + 1))

        # Eliminated players in reverse elimination order
        for i, (pid, name, hand) in enumerate(reversed(self.elimination_order)):
            standings.append((pid, name, len(active) + i + 1))

        return standings

    async def play_hand(
        self,
        get_action: Callable[[GameState, PlayerState], Awaitable[Action]]
    ) -> Optional[HandResult]:
        """
        Play a single hand of poker.

        Args:
            get_action: Async callback to get a player's action given game state.

        Returns:
            HandResult if hand completed, None if not enough players.
        """
        active = self.get_active_players()
        if len(active) < 2:
            return None

        self.hand_number += 1
        self.check_level_change()

        # Get current blinds
        small_blind, big_blind = self.get_blinds()

        # Create game for this hand
        game = PokerGame(
            players=active.copy(),
            small_blind=small_blind,
            big_blind=big_blind,
            button_seat=self.button_seat,
            hand_number=self.hand_number,
        )

        # Deal and post blinds
        game.deal_hole_cards()
        game.post_blinds()

        # Notify hand start
        if self.on_hand_start:
            await self.on_hand_start(self.hand_number, game.get_current_state())

        # Play the hand
        while not game.is_hand_complete():
            # Get current player
            state = game.get_current_state()
            current_player = state.current_player

            # Get action from player
            action = await get_action(state, current_player)

            # Apply action
            if not game.apply_action(action):
                # Invalid action - default to fold
                fold_action = Action(
                    player_id=current_player.player_id,
                    player_name=current_player.name,
                    action_type=ActionType.FOLD,
                    reasoning="(Invalid action - defaulted to fold)",
                )
                game.apply_action(fold_action)

            # Check if betting round is complete
            if game.is_betting_complete() and not game.is_hand_complete():
                game.next_street()

        # Resolve hand
        result = game.resolve_hand()

        # Update player stacks in tournament
        for player in self.players:
            game_player = next((p for p in game.players if p.player_id == player.player_id), None)
            if game_player:
                player.stack = game_player.stack

        # Notify hand end
        if self.on_hand_end:
            await self.on_hand_end(result)

        # Check eliminations
        eliminated = self.check_eliminations()
        for player in eliminated:
            if self.on_elimination:
                await self.on_elimination(player, self.hand_number)

        # Advance button
        self.advance_button()

        return result

    async def run(
        self,
        get_action: Callable[[GameState, PlayerState], Awaitable[Action]],
        max_hands: int = 1000,
    ) -> TournamentResult:
        """
        Run the complete tournament.

        Args:
            get_action: Async callback to get a player's action.
            max_hands: Maximum hands to play (safety limit).

        Returns:
            TournamentResult with final standings.
        """
        self.start_time = datetime.now()

        while not self.is_complete() and self.hand_number < max_hands:
            # Check for level change
            old_level = self.current_level
            self.check_level_change()
            if self.current_level != old_level and self.on_level_change:
                level = self.blind_schedule[min(self.current_level - 1, len(self.blind_schedule) - 1)]
                await self.on_level_change(level)

            # Play hand
            await self.play_hand(get_action)

        self.end_time = datetime.now()

        winner = self.get_winner()
        standings = self.get_standings()

        return TournamentResult(
            tournament_id=self.tournament_id,
            start_time=self.start_time,
            end_time=self.end_time,
            total_hands=self.hand_number,
            final_standings=standings,
            winner_id=winner.player_id if winner else "",
            winner_name=winner.name if winner else "",
        )

    def get_status_summary(self) -> str:
        """Get a human-readable status summary."""
        active = self.get_active_players()
        sb, bb = self.get_blinds()

        lines = [
            f"Tournament: {self.tournament_id}",
            f"Hand: {self.hand_number} | Level: {self.current_level} | Blinds: {sb}/{bb}",
            f"Players remaining: {len(active)}/{len(self.players)}",
            "",
            "Chip counts:",
        ]

        for player in sorted(active, key=lambda p: p.stack, reverse=True):
            lines.append(f"  {player.name}: ${player.stack:,}")

        if self.elimination_order:
            lines.append("")
            lines.append("Eliminated:")
            for pid, name, hand in self.elimination_order:
                lines.append(f"  {name} (hand {hand})")

        return "\n".join(lines)
