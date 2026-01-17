"""
Poker metrics computation.
Calculates standard poker statistics from tournament data.
"""
from dataclasses import dataclass, field
from typing import Optional
from collections import defaultdict

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from ..logging.models import (
    TournamentLog,
    HandLog,
    PlayerHandLog,
    ActionLog,
    PlayerResultLog,
)


@dataclass
class PlayerMetrics:
    """Comprehensive poker metrics for a player."""
    player_id: str
    player_name: str

    # Tournament metrics
    tournaments_played: int = 0
    tournament_wins: int = 0
    total_placements: list = field(default_factory=list)

    # Hand-level metrics
    hands_played: int = 0
    hands_won: int = 0

    # Action counts
    vpip_hands: int = 0  # Voluntarily put money in pot
    pfr_hands: int = 0   # Preflop raise
    three_bet_opportunities: int = 0
    three_bets: int = 0
    cbet_opportunities: int = 0
    cbets: int = 0
    wtsd_opportunities: int = 0  # Went to showdown opportunities
    wtsd: int = 0  # Went to showdown
    wsd: int = 0   # Won at showdown

    # Action totals
    folds: int = 0
    checks: int = 0
    calls: int = 0
    bets: int = 0
    raises: int = 0
    all_ins: int = 0

    # Aggression tracking
    aggressive_actions: int = 0  # bets + raises
    passive_actions: int = 0     # calls

    # Chips
    total_chips_won: int = 0
    total_chips_lost: int = 0

    # Performance
    total_latency_ms: float = 0
    total_tokens: int = 0
    total_decisions: int = 0
    total_errors: int = 0

    @property
    def win_rate(self) -> float:
        """Tournament win percentage."""
        if self.tournaments_played == 0:
            return 0
        return self.tournament_wins / self.tournaments_played * 100

    @property
    def avg_placement(self) -> float:
        """Average tournament placement."""
        if not self.total_placements:
            return 0
        return sum(self.total_placements) / len(self.total_placements)

    @property
    def vpip(self) -> float:
        """Voluntarily put money in pot percentage."""
        if self.hands_played == 0:
            return 0
        return self.vpip_hands / self.hands_played * 100

    @property
    def pfr(self) -> float:
        """Preflop raise percentage."""
        if self.hands_played == 0:
            return 0
        return self.pfr_hands / self.hands_played * 100

    @property
    def three_bet_pct(self) -> float:
        """3-bet percentage."""
        if self.three_bet_opportunities == 0:
            return 0
        return self.three_bets / self.three_bet_opportunities * 100

    @property
    def cbet_pct(self) -> float:
        """Continuation bet percentage."""
        if self.cbet_opportunities == 0:
            return 0
        return self.cbets / self.cbet_opportunities * 100

    @property
    def wtsd_pct(self) -> float:
        """Went to showdown percentage."""
        if self.wtsd_opportunities == 0:
            return 0
        return self.wtsd / self.wtsd_opportunities * 100

    @property
    def wsd_pct(self) -> float:
        """Won at showdown percentage."""
        if self.wtsd == 0:
            return 0
        return self.wsd / self.wtsd * 100

    @property
    def aggression_factor(self) -> float:
        """Aggression factor (bets+raises) / calls."""
        if self.passive_actions == 0:
            return float('inf') if self.aggressive_actions > 0 else 0
        return self.aggressive_actions / self.passive_actions

    @property
    def chips_per_hand(self) -> float:
        """Average chips won/lost per hand."""
        if self.hands_played == 0:
            return 0
        return (self.total_chips_won - self.total_chips_lost) / self.hands_played

    @property
    def avg_latency_ms(self) -> float:
        """Average decision latency."""
        if self.total_decisions == 0:
            return 0
        return self.total_latency_ms / self.total_decisions

    @property
    def error_rate(self) -> float:
        """Error rate percentage."""
        if self.total_decisions == 0:
            return 0
        return self.total_errors / self.total_decisions * 100

    def to_dict(self) -> dict:
        """Convert to dictionary for serialization."""
        return {
            "player_id": self.player_id,
            "player_name": self.player_name,
            "tournaments_played": self.tournaments_played,
            "tournament_wins": self.tournament_wins,
            "win_rate": round(self.win_rate, 1),
            "avg_placement": round(self.avg_placement, 2),
            "hands_played": self.hands_played,
            "vpip": round(self.vpip, 1),
            "pfr": round(self.pfr, 1),
            "three_bet_pct": round(self.three_bet_pct, 1),
            "cbet_pct": round(self.cbet_pct, 1),
            "aggression_factor": round(self.aggression_factor, 2),
            "wtsd_pct": round(self.wtsd_pct, 1),
            "wsd_pct": round(self.wsd_pct, 1),
            "chips_per_hand": round(self.chips_per_hand, 2),
            "avg_latency_ms": round(self.avg_latency_ms, 1),
            "error_rate": round(self.error_rate, 2),
        }


class PokerMetrics:
    """
    Computes poker metrics from tournament database.
    """

    def __init__(self, db_path: str = "data/tournaments/poker.db"):
        self.engine = create_engine(f"sqlite:///{db_path}")
        self._Session = sessionmaker(bind=self.engine)

    def _get_session(self):
        return self._Session()

    def compute_all_metrics(self) -> dict[str, PlayerMetrics]:
        """Compute metrics for all players across all tournaments."""
        metrics = {}

        with self._get_session() as session:
            # Get all player results
            results = session.query(PlayerResultLog).all()

            # Initialize metrics for each player
            for result in results:
                if result.player_id not in metrics:
                    metrics[result.player_id] = PlayerMetrics(
                        player_id=result.player_id,
                        player_name=result.player_name,
                    )

                m = metrics[result.player_id]
                m.tournaments_played += 1
                m.total_placements.append(result.finishing_position)

                if result.finishing_position == 1:
                    m.tournament_wins += 1

                # Aggregate stats from results
                m.folds += result.folds or 0
                m.checks += result.checks or 0
                m.calls += result.calls or 0
                m.raises += result.raises or 0
                m.all_ins += result.all_ins or 0
                m.total_decisions += result.total_decisions or 0
                m.total_latency_ms += result.total_latency_ms or 0
                m.total_tokens += result.total_tokens or 0
                m.total_errors += result.total_errors or 0

            # Process action-level data for detailed metrics
            self._compute_action_metrics(session, metrics)

        return metrics

    def _compute_action_metrics(self, session, metrics: dict[str, PlayerMetrics]):
        """Compute detailed metrics from action logs."""
        # Get all hands
        hands = session.query(HandLog).all()

        for hand in hands:
            # Get actions for this hand
            actions = session.query(ActionLog).filter_by(
                hand_id=hand.id
            ).order_by(ActionLog.action_order).all()

            # Get player hands for this hand
            player_hands = session.query(PlayerHandLog).filter_by(
                hand_id=hand.id
            ).all()

            # Track which players participated
            players_in_hand = {ph.player_id for ph in player_hands}

            # Track preflop actions for VPIP/PFR
            preflop_actions = [a for a in actions if a.street == "preflop"]
            has_raise = False
            raiser_id = None

            for action in preflop_actions:
                if action.player_id not in metrics:
                    continue

                m = metrics[action.player_id]

                if action.action_type in ("bet", "raise", "all-in"):
                    m.pfr_hands += 1
                    m.vpip_hands += 1
                    m.aggressive_actions += 1

                    if has_raise and raiser_id != action.player_id:
                        m.three_bets += 1

                    has_raise = True
                    raiser_id = action.player_id

                elif action.action_type == "call":
                    m.vpip_hands += 1
                    m.passive_actions += 1

                    if has_raise:
                        m.three_bet_opportunities += 1

            # Track showdown
            if hand.showdown_hands:
                showdown_players = set(hand.showdown_hands.keys())
                winner_ids = set(hand.winner_ids.split(",")) if hand.winner_ids else set()

                for player_id in players_in_hand:
                    if player_id not in metrics:
                        continue

                    m = metrics[player_id]
                    m.wtsd_opportunities += 1

                    if player_id in showdown_players:
                        m.wtsd += 1
                        if player_id in winner_ids:
                            m.wsd += 1

            # Track chip changes
            for ph in player_hands:
                if ph.player_id not in metrics:
                    continue

                m = metrics[ph.player_id]
                m.hands_played += 1

                if ph.chip_change and ph.chip_change > 0:
                    m.total_chips_won += ph.chip_change
                    m.hands_won += 1
                elif ph.chip_change and ph.chip_change < 0:
                    m.total_chips_lost += abs(ph.chip_change)

    def get_leaderboard(self) -> list[dict]:
        """Get leaderboard sorted by win rate."""
        metrics = self.compute_all_metrics()

        leaderboard = []
        for m in sorted(metrics.values(), key=lambda x: (-x.win_rate, x.avg_placement)):
            leaderboard.append(m.to_dict())

        return leaderboard

    def get_head_to_head(self) -> dict:
        """Get head-to-head win matrix."""
        with self._get_session() as session:
            tournaments = session.query(TournamentLog).all()

            # Count wins for each pair
            h2h = defaultdict(lambda: defaultdict(int))
            player_names = {}

            for t in tournaments:
                results = session.query(PlayerResultLog).filter_by(
                    tournament_id=t.tournament_id
                ).all()

                for r in results:
                    player_names[r.player_id] = r.player_name

                # Winner beat everyone else
                winner = next((r for r in results if r.finishing_position == 1), None)
                if winner:
                    for r in results:
                        if r.player_id != winner.player_id:
                            h2h[winner.player_id][r.player_id] += 1

        # Convert to readable format
        matrix = {}
        for p1_id, opponents in h2h.items():
            p1_name = player_names.get(p1_id, p1_id)
            matrix[p1_name] = {
                player_names.get(p2_id, p2_id): wins
                for p2_id, wins in opponents.items()
            }

        return matrix

    def get_style_profiles(self) -> dict[str, dict]:
        """Get playing style profile for each player."""
        metrics = self.compute_all_metrics()

        profiles = {}
        for m in metrics.values():
            # Categorize playing style
            style = []

            # Tightness (VPIP)
            if m.vpip < 20:
                style.append("Tight")
            elif m.vpip > 35:
                style.append("Loose")
            else:
                style.append("Balanced")

            # Aggression
            if m.aggression_factor > 3:
                style.append("Aggressive")
            elif m.aggression_factor < 1.5:
                style.append("Passive")
            else:
                style.append("Moderate")

            profiles[m.player_name] = {
                "style": " ".join(style),
                "vpip": m.vpip,
                "pfr": m.pfr,
                "aggression_factor": m.aggression_factor,
                "three_bet_pct": m.three_bet_pct,
                "wtsd_pct": m.wtsd_pct,
                "wsd_pct": m.wsd_pct,
            }

        return profiles
