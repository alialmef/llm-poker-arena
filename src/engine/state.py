"""
Game state representation for the poker tournament.
Clean, prompt-friendly state objects for LLM consumption.
"""
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class Street(Enum):
    """Betting rounds in Texas Hold'em."""
    PREFLOP = "preflop"
    FLOP = "flop"
    TURN = "turn"
    RIVER = "river"
    SHOWDOWN = "showdown"


class ActionType(Enum):
    """Possible poker actions."""
    FOLD = "fold"
    CHECK = "check"
    CALL = "call"
    BET = "bet"
    RAISE = "raise"
    ALL_IN = "all-in"

    @classmethod
    def from_string(cls, s: str) -> "ActionType":
        """Parse action from string, handling variations."""
        s = s.lower().strip()
        mappings = {
            "fold": cls.FOLD,
            "check": cls.CHECK,
            "call": cls.CALL,
            "bet": cls.BET,
            "raise": cls.RAISE,
            "all-in": cls.ALL_IN,
            "allin": cls.ALL_IN,
            "all in": cls.ALL_IN,
        }
        if s in mappings:
            return mappings[s]
        raise ValueError(f"Unknown action: {s}")


class Position(Enum):
    """Table positions."""
    BTN = "Button"
    SB = "Small Blind"
    BB = "Big Blind"
    UTG = "Under the Gun"
    MP = "Middle Position"
    CO = "Cutoff"


@dataclass
class Action:
    """A single poker action taken by a player."""
    player_id: str
    player_name: str
    action_type: ActionType
    amount: int = 0
    street: Street = Street.PREFLOP
    reasoning: str = ""

    def __str__(self) -> str:
        if self.action_type in (ActionType.FOLD, ActionType.CHECK):
            return f"{self.player_name} {self.action_type.value}s"
        elif self.action_type == ActionType.CALL:
            return f"{self.player_name} calls ${self.amount}"
        elif self.action_type in (ActionType.BET, ActionType.RAISE):
            return f"{self.player_name} {self.action_type.value}s to ${self.amount}"
        elif self.action_type == ActionType.ALL_IN:
            return f"{self.player_name} goes all-in for ${self.amount}"
        return f"{self.player_name} {self.action_type.value}"


@dataclass
class PlayerState:
    """State of a single player."""
    player_id: str
    name: str
    stack: int
    seat: int
    is_active: bool = True  # Still in tournament
    is_in_hand: bool = True  # Still in current hand
    is_all_in: bool = False
    current_bet: int = 0
    hole_cards: Optional[tuple[str, str]] = None
    position: Optional[Position] = None

    @property
    def is_eliminated(self) -> bool:
        return not self.is_active

    def __str__(self) -> str:
        status = "folded" if not self.is_in_hand else ("all-in" if self.is_all_in else "active")
        return f"{self.name}: ${self.stack} ({status})"


@dataclass
class GameState:
    """Complete game state for a single hand."""
    hand_number: int
    street: Street
    pot: int
    community_cards: list[str]
    players: list[PlayerState]
    current_player_idx: int
    action_history: list[Action] = field(default_factory=list)
    small_blind: int = 50
    big_blind: int = 100
    min_raise: int = 100
    button_seat: int = 0

    @property
    def current_player(self) -> PlayerState:
        return self.players[self.current_player_idx]

    @property
    def active_players(self) -> list[PlayerState]:
        """Players still in the hand (not folded)."""
        return [p for p in self.players if p.is_in_hand and p.is_active]

    @property
    def players_with_chips(self) -> list[PlayerState]:
        """Players still in tournament with chips."""
        return [p for p in self.players if p.is_active and p.stack > 0]

    def get_amount_to_call(self, player: PlayerState) -> int:
        """Calculate how much a player needs to call."""
        max_bet = max(p.current_bet for p in self.players)
        return max_bet - player.current_bet

    def get_min_raise_to(self, player: PlayerState) -> int:
        """Calculate minimum raise amount."""
        amount_to_call = self.get_amount_to_call(player)
        return player.current_bet + amount_to_call + self.min_raise

    def get_max_raise_to(self, player: PlayerState) -> int:
        """Calculate maximum raise (all-in)."""
        return player.stack + player.current_bet

    def get_valid_actions(self, player: PlayerState) -> list[tuple[ActionType, Optional[int], Optional[int]]]:
        """
        Get valid actions for a player.
        Returns list of (ActionType, min_amount, max_amount).
        """
        actions = []
        amount_to_call = self.get_amount_to_call(player)

        # Can always fold (unless already all-in or folded)
        if player.is_in_hand and not player.is_all_in:
            actions.append((ActionType.FOLD, None, None))

        # Check if can check (no bet to call)
        if amount_to_call == 0 and not player.is_all_in:
            actions.append((ActionType.CHECK, None, None))

        # Call if there's a bet to call
        if amount_to_call > 0 and not player.is_all_in:
            call_amount = min(amount_to_call, player.stack)
            actions.append((ActionType.CALL, call_amount, call_amount))

        # Raise/bet if have chips beyond call
        if not player.is_all_in and player.stack > amount_to_call:
            min_raise = self.get_min_raise_to(player)
            max_raise = self.get_max_raise_to(player)
            if min_raise <= max_raise:
                action_type = ActionType.BET if amount_to_call == 0 else ActionType.RAISE
                actions.append((action_type, min_raise, max_raise))

        # All-in is always an option if has chips
        if player.stack > 0 and not player.is_all_in:
            actions.append((ActionType.ALL_IN, player.stack, player.stack))

        return actions

    def format_valid_actions(self, player: PlayerState) -> str:
        """Format valid actions as a string for the prompt."""
        actions = self.get_valid_actions(player)
        lines = []
        for action_type, min_amt, max_amt in actions:
            if action_type in (ActionType.FOLD, ActionType.CHECK):
                lines.append(f"- {action_type.value}")
            elif action_type == ActionType.CALL:
                lines.append(f"- call ${min_amt}")
            elif action_type in (ActionType.BET, ActionType.RAISE):
                lines.append(f"- {action_type.value} to ${min_amt} - ${max_amt}")
            elif action_type == ActionType.ALL_IN:
                lines.append(f"- all-in for ${min_amt}")
        return "\n".join(lines)

    def format_community_cards(self) -> str:
        """Format community cards for display."""
        if not self.community_cards:
            return "None (preflop)"
        return " ".join(self.community_cards)

    def format_action_history(self) -> str:
        """Format action history for the prompt."""
        if not self.action_history:
            return "No actions yet"

        lines = []
        current_street = None
        for action in self.action_history:
            if action.street != current_street:
                current_street = action.street
                lines.append(f"\n[{current_street.value.upper()}]")
            lines.append(f"  {action}")
        return "\n".join(lines)

    def format_players_info(self, perspective_player_id: str) -> str:
        """Format player info from perspective of a specific player."""
        lines = []
        for player in self.players:
            if player.player_id == perspective_player_id:
                continue
            status = "folded" if not player.is_in_hand else ("all-in" if player.is_all_in else "active")
            pos = player.position.value if player.position else f"Seat {player.seat}"
            lines.append(f"- {player.name} ({pos}): ${player.stack} [{status}]")
        return "\n".join(lines)


@dataclass
class HandResult:
    """Result of a completed hand."""
    hand_number: int
    winners: list[str]  # player_ids
    pot: int
    community_cards: list[str]
    showdown_hands: dict[str, tuple[str, str]]  # player_id -> hole cards
    chip_changes: dict[str, int]  # player_id -> change in chips
