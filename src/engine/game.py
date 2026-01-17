"""
Poker game engine wrapper around PokerKit.
Manages a single hand of No-Limit Texas Hold'em.
"""
import random
from typing import Optional, Callable, Awaitable
from dataclasses import dataclass

from .state import (
    GameState,
    PlayerState,
    Action,
    ActionType,
    Street,
    Position,
    HandResult,
)


# Card representation
RANKS = ['2', '3', '4', '5', '6', '7', '8', '9', 'T', 'J', 'Q', 'K', 'A']
SUITS = ['h', 'd', 'c', 's']  # hearts, diamonds, clubs, spades


def create_deck() -> list[str]:
    """Create a standard 52-card deck."""
    return [f"{r}{s}" for r in RANKS for s in SUITS]


def card_to_display(card: str) -> str:
    """Convert card code to display format (e.g., 'Ah' -> 'A♥')."""
    suit_symbols = {'h': '♥', 'd': '♦', 'c': '♣', 's': '♠'}
    rank, suit = card[0], card[1]
    return f"{rank}{suit_symbols.get(suit, suit)}"


def evaluate_hand(hole_cards: tuple[str, str], community: list[str]) -> tuple[int, str]:
    """
    Evaluate a poker hand. Returns (rank_score, hand_name).
    Higher score = better hand.

    This is a simplified evaluator. For production, use a proper library.
    """
    all_cards = list(hole_cards) + community
    if len(all_cards) < 5:
        return (0, "incomplete")

    # Parse cards
    parsed = []
    for card in all_cards:
        rank_idx = RANKS.index(card[0])
        suit = card[1]
        parsed.append((rank_idx, suit))

    # Sort by rank descending
    parsed.sort(key=lambda x: x[0], reverse=True)

    # Count ranks and suits
    rank_counts = {}
    suit_counts = {}
    for rank, suit in parsed:
        rank_counts[rank] = rank_counts.get(rank, 0) + 1
        suit_counts[suit] = suit_counts.get(suit, 0) + 1

    # Check for flush
    flush_suit = None
    for suit, count in suit_counts.items():
        if count >= 5:
            flush_suit = suit
            break

    # Check for straight
    ranks_present = sorted(set(r for r, s in parsed), reverse=True)
    # Add low ace for wheel
    if 12 in ranks_present:  # Ace
        ranks_present.append(-1)

    straight_high = None
    for i in range(len(ranks_present) - 4):
        if all(ranks_present[i] - j == ranks_present[i + j] for j in range(5)):
            straight_high = ranks_present[i]
            break

    # Get counts sorted
    counts = sorted(rank_counts.items(), key=lambda x: (x[1], x[0]), reverse=True)

    # Determine hand
    is_flush = flush_suit is not None
    is_straight = straight_high is not None

    if is_flush and is_straight:
        # Check straight flush
        flush_cards = [(r, s) for r, s in parsed if s == flush_suit]
        flush_ranks = sorted(set(r for r, s in flush_cards), reverse=True)
        if 12 in flush_ranks:
            flush_ranks.append(-1)
        sf_high = None
        for i in range(len(flush_ranks) - 4):
            if all(flush_ranks[i] - j == flush_ranks[i + j] for j in range(5)):
                sf_high = flush_ranks[i]
                break
        if sf_high is not None:
            if sf_high == 12:
                return (9000000, "Royal Flush")
            return (8000000 + sf_high, "Straight Flush")

    if counts[0][1] == 4:
        return (7000000 + counts[0][0] * 100 + counts[1][0], "Four of a Kind")

    if counts[0][1] == 3 and counts[1][1] >= 2:
        return (6000000 + counts[0][0] * 100 + counts[1][0], "Full House")

    if is_flush:
        flush_cards = sorted([r for r, s in parsed if s == flush_suit], reverse=True)[:5]
        score = sum(r * (15 ** (4 - i)) for i, r in enumerate(flush_cards))
        return (5000000 + score, "Flush")

    if is_straight:
        return (4000000 + straight_high, "Straight")

    if counts[0][1] == 3:
        kickers = sorted([r for r, c in counts if c == 1], reverse=True)[:2]
        return (3000000 + counts[0][0] * 1000 + sum(kickers), "Three of a Kind")

    if counts[0][1] == 2 and counts[1][1] == 2:
        pairs = sorted([r for r, c in counts if c == 2], reverse=True)
        kicker = max(r for r, c in counts if c == 1)
        return (2000000 + pairs[0] * 1000 + pairs[1] * 10 + kicker, "Two Pair")

    if counts[0][1] == 2:
        kickers = sorted([r for r, c in counts if c == 1], reverse=True)[:3]
        return (1000000 + counts[0][0] * 10000 + sum(k * (15 ** (2 - i)) for i, k in enumerate(kickers)), "One Pair")

    # High card
    highs = [r for r, s in parsed[:5]]
    score = sum(r * (15 ** (4 - i)) for i, r in enumerate(highs))
    return (score, "High Card")


@dataclass
class PokerGame:
    """
    Manages a single hand of No-Limit Texas Hold'em.
    """
    players: list[PlayerState]
    small_blind: int
    big_blind: int
    button_seat: int
    hand_number: int = 1

    # Internal state
    deck: list[str] = None
    community_cards: list[str] = None
    pot: int = 0
    current_street: Street = Street.PREFLOP
    action_history: list[Action] = None
    current_player_idx: int = 0
    min_raise: int = 0
    last_raiser_idx: Optional[int] = None
    betting_round_complete: bool = False

    def __post_init__(self):
        self.deck = create_deck()
        random.shuffle(self.deck)
        self.community_cards = []
        self.action_history = []
        self.min_raise = self.big_blind

    def _get_position(self, seat: int) -> Position:
        """Get position name based on seat relative to button."""
        num_active = len([p for p in self.players if p.is_active])
        btn_idx = next(i for i, p in enumerate(self.players) if p.seat == self.button_seat)

        # Find this player's offset from button
        player_idx = next(i for i, p in enumerate(self.players) if p.seat == seat)
        offset = (player_idx - btn_idx) % num_active

        if num_active <= 2:
            return Position.BTN if offset == 0 else Position.BB

        positions = [Position.BTN, Position.SB, Position.BB]
        if num_active >= 4:
            positions.append(Position.UTG)
        if num_active >= 5:
            positions.append(Position.MP)
        if num_active >= 6:
            positions.insert(-1, Position.CO)  # Before last position

        if offset < len(positions):
            return positions[offset]
        return Position.MP

    def deal_hole_cards(self):
        """Deal 2 cards to each active player."""
        for player in self.players:
            if player.is_active:
                card1 = self.deck.pop()
                card2 = self.deck.pop()
                player.hole_cards = (card1, card2)
                player.is_in_hand = True
                player.is_all_in = False
                player.current_bet = 0
                player.position = self._get_position(player.seat)

    def post_blinds(self):
        """Post small and big blinds."""
        active = [p for p in self.players if p.is_active]
        if len(active) < 2:
            return

        btn_idx = next((i for i, p in enumerate(active) if p.seat == self.button_seat), 0)

        # Small blind
        sb_idx = (btn_idx + 1) % len(active)
        sb_player = active[sb_idx]
        sb_amount = min(self.small_blind, sb_player.stack)
        sb_player.stack -= sb_amount
        sb_player.current_bet = sb_amount
        self.pot += sb_amount
        if sb_player.stack == 0:
            sb_player.is_all_in = True

        # Big blind
        bb_idx = (btn_idx + 2) % len(active)
        bb_player = active[bb_idx]
        bb_amount = min(self.big_blind, bb_player.stack)
        bb_player.stack -= bb_amount
        bb_player.current_bet = bb_amount
        self.pot += bb_amount
        if bb_player.stack == 0:
            bb_player.is_all_in = True

        # Action starts after big blind (UTG)
        self.current_player_idx = self._get_next_active_idx((bb_idx + 1) % len(active))
        self.last_raiser_idx = bb_idx

    def _get_next_active_idx(self, start_idx: int) -> int:
        """Find next player who can act."""
        active = [p for p in self.players if p.is_active]
        for i in range(len(active)):
            idx = (start_idx + i) % len(active)
            player = active[idx]
            if player.is_in_hand and not player.is_all_in:
                return idx
        return start_idx

    def deal_flop(self):
        """Deal the flop (3 community cards)."""
        self.deck.pop()  # Burn card
        self.community_cards.extend([self.deck.pop() for _ in range(3)])
        self.current_street = Street.FLOP
        self._reset_betting_round()

    def deal_turn(self):
        """Deal the turn (1 community card)."""
        self.deck.pop()  # Burn card
        self.community_cards.append(self.deck.pop())
        self.current_street = Street.TURN
        self._reset_betting_round()

    def deal_river(self):
        """Deal the river (1 community card)."""
        self.deck.pop()  # Burn card
        self.community_cards.append(self.deck.pop())
        self.current_street = Street.RIVER
        self._reset_betting_round()

    def _reset_betting_round(self):
        """Reset for a new betting round."""
        for player in self.players:
            player.current_bet = 0
        self.min_raise = self.big_blind
        self.last_raiser_idx = None
        self.betting_round_complete = False

        # Action starts left of button
        active = [p for p in self.players if p.is_active]
        btn_idx = next((i for i, p in enumerate(active) if p.seat == self.button_seat), 0)
        self.current_player_idx = self._get_next_active_idx((btn_idx + 1) % len(active))

    def get_current_state(self) -> GameState:
        """Get the current game state."""
        return GameState(
            hand_number=self.hand_number,
            street=self.current_street,
            pot=self.pot,
            community_cards=[card_to_display(c) for c in self.community_cards],
            players=self.players.copy(),
            current_player_idx=self.current_player_idx,
            action_history=self.action_history.copy(),
            small_blind=self.small_blind,
            big_blind=self.big_blind,
            min_raise=self.min_raise,
            button_seat=self.button_seat,
        )

    def apply_action(self, action: Action) -> bool:
        """
        Apply a player action. Returns True if valid, False otherwise.
        """
        active = [p for p in self.players if p.is_active]
        player = active[self.current_player_idx]

        if player.player_id != action.player_id:
            return False

        action.street = self.current_street

        if action.action_type == ActionType.FOLD:
            player.is_in_hand = False

        elif action.action_type == ActionType.CHECK:
            max_bet = max(p.current_bet for p in active)
            if player.current_bet < max_bet:
                return False  # Can't check if there's a bet

        elif action.action_type == ActionType.CALL:
            max_bet = max(p.current_bet for p in active)
            call_amount = min(max_bet - player.current_bet, player.stack)
            player.stack -= call_amount
            player.current_bet += call_amount
            self.pot += call_amount
            if player.stack == 0:
                player.is_all_in = True
            action.amount = call_amount

        elif action.action_type in (ActionType.BET, ActionType.RAISE):
            # Validate raise amount
            max_bet = max(p.current_bet for p in active)
            amount_to_call = max_bet - player.current_bet
            raise_amount = action.amount - player.current_bet

            if raise_amount < self.min_raise and player.stack > action.amount - player.current_bet:
                # Raise too small (unless it's all-in)
                return False

            total_to_put_in = action.amount - player.current_bet
            if total_to_put_in > player.stack:
                total_to_put_in = player.stack
                action.amount = player.current_bet + total_to_put_in

            player.stack -= total_to_put_in
            self.pot += total_to_put_in

            # Update min raise
            raise_size = action.amount - max_bet
            if raise_size > self.min_raise:
                self.min_raise = raise_size

            player.current_bet = action.amount
            self.last_raiser_idx = self.current_player_idx

            if player.stack == 0:
                player.is_all_in = True

        elif action.action_type == ActionType.ALL_IN:
            amount = player.stack
            player.current_bet += amount
            self.pot += amount
            player.stack = 0
            player.is_all_in = True
            action.amount = amount

            # Check if this is a raise
            max_bet = max(p.current_bet for p in active if p.player_id != player.player_id)
            if player.current_bet > max_bet:
                self.last_raiser_idx = self.current_player_idx

        self.action_history.append(action)

        # Move to next player
        self._advance_action()
        return True

    def _advance_action(self):
        """Advance to the next player or end betting round."""
        active = [p for p in self.players if p.is_active]
        players_in_hand = [p for p in active if p.is_in_hand]
        players_can_act = [p for p in players_in_hand if not p.is_all_in]

        # Only one player left - hand over
        if len(players_in_hand) <= 1:
            self.betting_round_complete = True
            return

        # All players all-in or no one can act
        if len(players_can_act) == 0:
            self.betting_round_complete = True
            return

        # Find next player who can act
        next_idx = (self.current_player_idx + 1) % len(active)
        checked_all = False

        while not checked_all:
            player = active[next_idx]
            if player.is_in_hand and not player.is_all_in:
                # Check if betting round is complete
                max_bet = max(p.current_bet for p in active)

                # If this player has matched the bet and we've gone around
                if next_idx == self.last_raiser_idx:
                    self.betting_round_complete = True
                    return

                if self.last_raiser_idx is None and next_idx == self._get_first_actor_idx():
                    # Checked around
                    self.betting_round_complete = True
                    return

                self.current_player_idx = next_idx
                return

            next_idx = (next_idx + 1) % len(active)
            if next_idx == self.current_player_idx:
                checked_all = True

        self.betting_round_complete = True

    def _get_first_actor_idx(self) -> int:
        """Get index of first player to act in current round."""
        active = [p for p in self.players if p.is_active]
        btn_idx = next((i for i, p in enumerate(active) if p.seat == self.button_seat), 0)
        return self._get_next_active_idx((btn_idx + 1) % len(active))

    def is_hand_complete(self) -> bool:
        """Check if the hand is complete."""
        active = [p for p in self.players if p.is_active]
        players_in_hand = [p for p in active if p.is_in_hand]

        if len(players_in_hand) <= 1:
            return True

        if self.current_street == Street.RIVER and self.betting_round_complete:
            return True

        return False

    def is_betting_complete(self) -> bool:
        """Check if current betting round is complete."""
        return self.betting_round_complete

    def resolve_hand(self) -> HandResult:
        """Resolve the hand and return results."""
        active = [p for p in self.players if p.is_active]
        players_in_hand = [p for p in active if p.is_in_hand]

        chip_changes = {p.player_id: 0 for p in self.players}

        # If only one player left, they win
        if len(players_in_hand) == 1:
            winner = players_in_hand[0]
            winner.stack += self.pot
            chip_changes[winner.player_id] = self.pot

            return HandResult(
                hand_number=self.hand_number,
                winners=[winner.player_id],
                pot=self.pot,
                community_cards=self.community_cards,
                showdown_hands={},
                chip_changes=chip_changes,
            )

        # Showdown - evaluate hands
        hand_values = {}
        showdown_hands = {}
        for player in players_in_hand:
            if player.hole_cards:
                score, name = evaluate_hand(player.hole_cards, self.community_cards)
                hand_values[player.player_id] = (score, name)
                showdown_hands[player.player_id] = player.hole_cards

        # Find winner(s)
        max_score = max(v[0] for v in hand_values.values())
        winners = [pid for pid, (score, _) in hand_values.items() if score == max_score]

        # Split pot among winners
        share = self.pot // len(winners)
        remainder = self.pot % len(winners)

        for pid in winners:
            player = next(p for p in self.players if p.player_id == pid)
            player.stack += share
            chip_changes[pid] = share

        # Give remainder to first winner (arbitrary but consistent)
        if remainder > 0:
            first_winner = next(p for p in self.players if p.player_id == winners[0])
            first_winner.stack += remainder
            chip_changes[winners[0]] += remainder

        return HandResult(
            hand_number=self.hand_number,
            winners=winners,
            pot=self.pot,
            community_cards=self.community_cards,
            showdown_hands=showdown_hands,
            chip_changes=chip_changes,
        )

    def next_street(self):
        """Advance to the next street."""
        if self.current_street == Street.PREFLOP:
            self.deal_flop()
        elif self.current_street == Street.FLOP:
            self.deal_turn()
        elif self.current_street == Street.TURN:
            self.deal_river()
        elif self.current_street == Street.RIVER:
            self.current_street = Street.SHOWDOWN
