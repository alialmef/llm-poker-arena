"""
Tests for the poker engine.
"""
import pytest
from src.engine.state import (
    GameState,
    PlayerState,
    Action,
    ActionType,
    Street,
    Position,
)
from src.engine.game import PokerGame, create_deck, evaluate_hand
from src.engine.tournament import Tournament


class TestDeck:
    def test_deck_has_52_cards(self):
        deck = create_deck()
        assert len(deck) == 52

    def test_deck_has_unique_cards(self):
        deck = create_deck()
        assert len(set(deck)) == 52


class TestHandEvaluation:
    def test_high_card(self):
        score, name = evaluate_hand(("2h", "7d"), ["Ac", "Ks", "9h", "4d", "3c"])
        assert name == "High Card"

    def test_pair(self):
        score, name = evaluate_hand(("Ah", "Ad"), ["Kc", "Qs", "9h", "4d", "3c"])
        assert name == "One Pair"

    def test_two_pair(self):
        score, name = evaluate_hand(("Ah", "Kh"), ["Ac", "Ks", "9h", "4d", "3c"])
        assert name == "Two Pair"

    def test_three_of_a_kind(self):
        score, name = evaluate_hand(("Ah", "Ad"), ["Ac", "Ks", "9h", "4d", "3c"])
        assert name == "Three of a Kind"

    def test_straight(self):
        score, name = evaluate_hand(("5h", "6d"), ["7c", "8s", "9h", "2d", "3c"])
        assert name == "Straight"

    def test_flush(self):
        score, name = evaluate_hand(("2h", "7h"), ["Ah", "Kh", "9h", "4d", "3c"])
        assert name == "Flush"

    def test_full_house(self):
        score, name = evaluate_hand(("Ah", "Ad"), ["Ac", "Ks", "Kh", "4d", "3c"])
        assert name == "Full House"

    def test_four_of_a_kind(self):
        score, name = evaluate_hand(("Ah", "Ad"), ["Ac", "As", "Kh", "4d", "3c"])
        assert name == "Four of a Kind"

    def test_straight_flush(self):
        score, name = evaluate_hand(("5h", "6h"), ["7h", "8h", "9h", "2d", "3c"])
        assert name == "Straight Flush"

    def test_royal_flush(self):
        score, name = evaluate_hand(("Ah", "Kh"), ["Qh", "Jh", "Th", "2d", "3c"])
        assert name == "Royal Flush"


class TestPokerGame:
    def setup_method(self):
        """Set up a basic game with 3 players."""
        self.players = [
            PlayerState(player_id="p1", name="Player 1", stack=1000, seat=0),
            PlayerState(player_id="p2", name="Player 2", stack=1000, seat=1),
            PlayerState(player_id="p3", name="Player 3", stack=1000, seat=2),
        ]
        self.game = PokerGame(
            players=self.players,
            small_blind=10,
            big_blind=20,
            button_seat=0,
        )

    def test_game_initialization(self):
        assert len(self.game.deck) == 52
        assert self.game.pot == 0
        assert self.game.current_street == Street.PREFLOP

    def test_deal_hole_cards(self):
        self.game.deal_hole_cards()
        for player in self.players:
            assert player.hole_cards is not None
            assert len(player.hole_cards) == 2

    def test_post_blinds(self):
        self.game.deal_hole_cards()
        self.game.post_blinds()

        # SB should have posted 10, BB should have posted 20
        assert self.game.pot == 30

    def test_fold_action(self):
        self.game.deal_hole_cards()
        self.game.post_blinds()

        state = self.game.get_current_state()
        current_player = state.current_player

        action = Action(
            player_id=current_player.player_id,
            player_name=current_player.name,
            action_type=ActionType.FOLD,
        )

        result = self.game.apply_action(action)
        assert result is True
        assert not current_player.is_in_hand


class TestGameState:
    def test_valid_actions_preflop(self):
        players = [
            PlayerState(player_id="p1", name="Player 1", stack=1000, seat=0),
            PlayerState(player_id="p2", name="Player 2", stack=1000, seat=1),
        ]

        state = GameState(
            hand_number=1,
            street=Street.PREFLOP,
            pot=30,
            community_cards=[],
            players=players,
            current_player_idx=0,
            small_blind=10,
            big_blind=20,
        )

        # Set up as if BB has posted
        players[1].current_bet = 20

        actions = state.get_valid_actions(players[0])
        action_types = [a[0] for a in actions]

        assert ActionType.FOLD in action_types
        assert ActionType.CALL in action_types or ActionType.RAISE in action_types


class TestTournament:
    def test_tournament_initialization(self):
        players = [
            PlayerState(player_id="p1", name="Player 1", stack=0, seat=0),
            PlayerState(player_id="p2", name="Player 2", stack=0, seat=1),
        ]

        tournament = Tournament(
            tournament_id="test",
            players=players,
            starting_chips=10000,
        )

        assert players[0].stack == 10000
        assert players[1].stack == 10000

    def test_blind_schedule(self):
        players = [
            PlayerState(player_id="p1", name="Player 1", stack=0, seat=0),
        ]

        tournament = Tournament(
            tournament_id="test",
            players=players,
        )

        # Level 1
        sb, bb = tournament.get_blinds()
        assert sb == 50
        assert bb == 100

        # Advance to level 2
        tournament.hand_number = 21
        tournament.check_level_change()
        sb, bb = tournament.get_blinds()
        assert sb == 75
        assert bb == 150


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
