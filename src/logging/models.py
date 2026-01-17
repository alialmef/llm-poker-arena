"""
Data models for tournament logging.
Uses SQLAlchemy for database storage.
"""
from datetime import datetime
from typing import Optional
from sqlalchemy import (
    create_engine,
    Column,
    Integer,
    String,
    Float,
    DateTime,
    Text,
    ForeignKey,
    JSON,
)
from sqlalchemy.orm import declarative_base, relationship, sessionmaker

Base = declarative_base()


class TournamentLog(Base):
    """Log of a complete tournament."""
    __tablename__ = "tournaments"

    id = Column(Integer, primary_key=True, autoincrement=True)
    tournament_id = Column(String(100), unique=True, nullable=False, index=True)
    start_time = Column(DateTime, nullable=False)
    end_time = Column(DateTime)
    total_hands = Column(Integer, default=0)
    winner_id = Column(String(100))
    winner_name = Column(String(100))
    config = Column(JSON)  # Tournament configuration

    # Relationships
    hands = relationship("HandLog", back_populates="tournament", cascade="all, delete-orphan")
    player_results = relationship("PlayerResultLog", back_populates="tournament", cascade="all, delete-orphan")


class HandLog(Base):
    """Log of a single hand."""
    __tablename__ = "hands"

    id = Column(Integer, primary_key=True, autoincrement=True)
    tournament_id = Column(String(100), ForeignKey("tournaments.tournament_id"), nullable=False, index=True)
    hand_number = Column(Integer, nullable=False)
    small_blind = Column(Integer)
    big_blind = Column(Integer)
    community_cards = Column(String(50))  # Comma-separated card codes
    pot = Column(Integer)
    winner_ids = Column(String(500))  # Comma-separated player IDs
    showdown_hands = Column(JSON)  # {player_id: [card1, card2]}

    # Relationships
    tournament = relationship("TournamentLog", back_populates="hands")
    actions = relationship("ActionLog", back_populates="hand", cascade="all, delete-orphan")
    player_hands = relationship("PlayerHandLog", back_populates="hand", cascade="all, delete-orphan")


class PlayerHandLog(Base):
    """Log of a player's participation in a hand."""
    __tablename__ = "player_hands"

    id = Column(Integer, primary_key=True, autoincrement=True)
    hand_id = Column(Integer, ForeignKey("hands.id"), nullable=False, index=True)
    player_id = Column(String(100), nullable=False, index=True)
    player_name = Column(String(100))
    seat = Column(Integer)
    position = Column(String(20))
    hole_cards = Column(String(10))  # e.g., "Ah,Kd"
    stack_start = Column(Integer)
    stack_end = Column(Integer)
    chip_change = Column(Integer)

    # Relationships
    hand = relationship("HandLog", back_populates="player_hands")


class ActionLog(Base):
    """Log of a single action in a hand."""
    __tablename__ = "actions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    hand_id = Column(Integer, ForeignKey("hands.id"), nullable=False, index=True)
    player_id = Column(String(100), nullable=False, index=True)
    player_name = Column(String(100))
    street = Column(String(20))  # preflop, flop, turn, river
    action_type = Column(String(20))  # fold, check, call, raise, all-in
    amount = Column(Integer, default=0)
    reasoning = Column(Text)
    raw_response = Column(Text)
    latency_ms = Column(Float)
    tokens_used = Column(Integer)
    retries = Column(Integer, default=0)
    error = Column(Text)
    action_order = Column(Integer)  # Order within the hand

    # Relationships
    hand = relationship("HandLog", back_populates="actions")


class PlayerResultLog(Base):
    """Final result for a player in a tournament."""
    __tablename__ = "player_results"

    id = Column(Integer, primary_key=True, autoincrement=True)
    tournament_id = Column(String(100), ForeignKey("tournaments.tournament_id"), nullable=False, index=True)
    player_id = Column(String(100), nullable=False, index=True)
    player_name = Column(String(100))
    finishing_position = Column(Integer)
    hands_played = Column(Integer)
    elimination_hand = Column(Integer)  # Hand number when eliminated, NULL if winner

    # Aggregate stats
    total_decisions = Column(Integer, default=0)
    total_tokens = Column(Integer, default=0)
    total_latency_ms = Column(Float, default=0)
    total_retries = Column(Integer, default=0)
    total_errors = Column(Integer, default=0)

    # Action counts
    folds = Column(Integer, default=0)
    checks = Column(Integer, default=0)
    calls = Column(Integer, default=0)
    raises = Column(Integer, default=0)
    all_ins = Column(Integer, default=0)

    # Relationships
    tournament = relationship("TournamentLog", back_populates="player_results")


def create_database(db_path: str = "data/tournaments/poker.db"):
    """Create database and tables."""
    engine = create_engine(f"sqlite:///{db_path}")
    Base.metadata.create_all(engine)
    return engine


def get_session(engine):
    """Get a database session."""
    Session = sessionmaker(bind=engine)
    return Session()
