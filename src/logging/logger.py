"""
Tournament logger for recording all game data.
"""
import os
from datetime import datetime
from typing import Optional
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session

from .models import (
    Base,
    TournamentLog,
    HandLog,
    PlayerHandLog,
    ActionLog,
    PlayerResultLog,
)
from ..engine.state import GameState, PlayerState, Action, HandResult, Street
from ..players.base import PlayerAction, LLMStats


class TournamentLogger:
    """
    Logs all tournament data to SQLite database.
    """

    def __init__(self, db_path: str = "data/tournaments/poker.db"):
        self.db_path = db_path

        # Ensure directory exists
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)

        # Create engine and tables
        self.engine = create_engine(f"sqlite:///{db_path}")
        Base.metadata.create_all(self.engine)

        # Session factory
        self._Session = sessionmaker(bind=self.engine)

        # Current state
        self._current_tournament_id: Optional[str] = None
        self._current_hand_id: Optional[int] = None
        self._action_order: int = 0
        self._player_stacks: dict[str, int] = {}  # Track stacks at hand start

    def _get_session(self) -> Session:
        return self._Session()

    def start_tournament(
        self,
        tournament_id: str,
        players: list[PlayerState],
        config: dict = None,
    ):
        """Log tournament start."""
        self._current_tournament_id = tournament_id

        with self._get_session() as session:
            tournament = TournamentLog(
                tournament_id=tournament_id,
                start_time=datetime.now(),
                config=config or {},
            )
            session.add(tournament)
            session.commit()

    def end_tournament(
        self,
        winner_id: str,
        winner_name: str,
        total_hands: int,
        player_stats: dict[str, LLMStats],
        final_standings: list[tuple[str, str, int]],
    ):
        """Log tournament end."""
        with self._get_session() as session:
            tournament = session.query(TournamentLog).filter_by(
                tournament_id=self._current_tournament_id
            ).first()

            if tournament:
                tournament.end_time = datetime.now()
                tournament.winner_id = winner_id
                tournament.winner_name = winner_name
                tournament.total_hands = total_hands

                # Log player results
                for player_id, player_name, position in final_standings:
                    stats = player_stats.get(player_id)

                    result = PlayerResultLog(
                        tournament_id=self._current_tournament_id,
                        player_id=player_id,
                        player_name=player_name,
                        finishing_position=position,
                        hands_played=total_hands,  # Approximate
                    )

                    if stats:
                        result.total_decisions = stats.total_decisions
                        result.total_tokens = stats.total_tokens
                        result.total_latency_ms = stats.total_latency_ms
                        result.total_retries = stats.retries
                        result.total_errors = stats.errors
                        result.folds = stats.folds
                        result.checks = stats.checks
                        result.calls = stats.calls
                        result.raises = stats.raises
                        result.all_ins = stats.all_ins

                    session.add(result)

                session.commit()

    def start_hand(
        self,
        hand_number: int,
        game_state: GameState,
    ):
        """Log hand start."""
        self._action_order = 0

        # Record starting stacks
        self._player_stacks = {p.player_id: p.stack for p in game_state.players}

        with self._get_session() as session:
            hand = HandLog(
                tournament_id=self._current_tournament_id,
                hand_number=hand_number,
                small_blind=game_state.small_blind,
                big_blind=game_state.big_blind,
            )
            session.add(hand)
            session.commit()
            self._current_hand_id = hand.id

            # Log player participation
            for player in game_state.players:
                if player.is_active:
                    hole_cards = ""
                    if player.hole_cards:
                        hole_cards = ",".join(player.hole_cards)

                    player_hand = PlayerHandLog(
                        hand_id=self._current_hand_id,
                        player_id=player.player_id,
                        player_name=player.name,
                        seat=player.seat,
                        position=player.position.value if player.position else "",
                        hole_cards=hole_cards,
                        stack_start=player.stack,
                    )
                    session.add(player_hand)

            session.commit()

    def log_action(
        self,
        player_action: PlayerAction,
        street: Street,
    ):
        """Log a player action."""
        self._action_order += 1

        with self._get_session() as session:
            action_log = ActionLog(
                hand_id=self._current_hand_id,
                player_id=player_action.action.player_id,
                player_name=player_action.action.player_name,
                street=street.value,
                action_type=player_action.action.action_type.value,
                amount=player_action.action.amount,
                reasoning=player_action.action.reasoning,
                raw_response=player_action.raw_response,
                latency_ms=player_action.latency_ms,
                tokens_used=player_action.tokens_used,
                retries=player_action.retries,
                error=player_action.error,
                action_order=self._action_order,
            )
            session.add(action_log)
            session.commit()

    def end_hand(self, result: HandResult):
        """Log hand end."""
        with self._get_session() as session:
            hand = session.query(HandLog).filter_by(id=self._current_hand_id).first()

            if hand:
                hand.community_cards = ",".join(result.community_cards)
                hand.pot = result.pot
                hand.winner_ids = ",".join(result.winners)
                hand.showdown_hands = {
                    pid: list(cards) for pid, cards in result.showdown_hands.items()
                }

                # Update player hand results
                for player_hand in session.query(PlayerHandLog).filter_by(
                    hand_id=self._current_hand_id
                ).all():
                    stack_start = self._player_stacks.get(player_hand.player_id, 0)
                    chip_change = result.chip_changes.get(player_hand.player_id, 0)
                    player_hand.stack_end = stack_start + chip_change
                    player_hand.chip_change = chip_change

                session.commit()

    def get_tournament_summary(self, tournament_id: str = None) -> dict:
        """Get summary of a tournament."""
        tid = tournament_id or self._current_tournament_id

        with self._get_session() as session:
            tournament = session.query(TournamentLog).filter_by(
                tournament_id=tid
            ).first()

            if not tournament:
                return {}

            player_results = session.query(PlayerResultLog).filter_by(
                tournament_id=tid
            ).order_by(PlayerResultLog.finishing_position).all()

            return {
                "tournament_id": tournament.tournament_id,
                "start_time": tournament.start_time.isoformat() if tournament.start_time else None,
                "end_time": tournament.end_time.isoformat() if tournament.end_time else None,
                "total_hands": tournament.total_hands,
                "winner": tournament.winner_name,
                "standings": [
                    {
                        "position": r.finishing_position,
                        "player": r.player_name,
                        "decisions": r.total_decisions,
                        "avg_latency_ms": r.total_latency_ms / r.total_decisions if r.total_decisions else 0,
                    }
                    for r in player_results
                ],
            }
