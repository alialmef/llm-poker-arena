"""
Visualization utilities for poker tournament analysis.
"""
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from typing import Optional

from .metrics import PokerMetrics, PlayerMetrics


class PokerVisualizer:
    """
    Creates visualizations from poker tournament data.
    """

    def __init__(
        self,
        db_path: str = "data/tournaments/poker.db",
        output_dir: str = "data/analysis",
    ):
        self.metrics = PokerMetrics(db_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        # Color scheme for models
        self.colors = {
            "GPT-5.2 Pro": "#10a37f",      # OpenAI green
            "Claude Opus 4.5": "#cc785c",   # Anthropic orange
            "Grok 4": "#000000",            # xAI black
            "Gemini 3 Pro": "#4285f4",      # Google blue
            "DeepSeek V3.2": "#7c3aed",     # Purple
            "MAI": "#ef4444",               # Red
        }

    def _get_color(self, name: str) -> str:
        return self.colors.get(name, "#666666")

    def plot_leaderboard(self, save: bool = True) -> Optional[str]:
        """Create a leaderboard bar chart."""
        leaderboard = self.metrics.get_leaderboard()

        if not leaderboard:
            print("No data to plot")
            return None

        fig, ax = plt.subplots(figsize=(10, 6))

        names = [p["player_name"] for p in leaderboard]
        wins = [p["tournament_wins"] for p in leaderboard]
        win_rates = [p["win_rate"] for p in leaderboard]
        colors = [self._get_color(n) for n in names]

        bars = ax.barh(names, wins, color=colors)

        # Add win rate labels
        for bar, rate in zip(bars, win_rates):
            ax.text(
                bar.get_width() + 0.5,
                bar.get_y() + bar.get_height() / 2,
                f"{rate:.1f}%",
                va="center",
                fontsize=10,
            )

        ax.set_xlabel("Tournament Wins")
        ax.set_title("LLM Poker Tournament Leaderboard")
        ax.invert_yaxis()

        plt.tight_layout()

        if save:
            path = self.output_dir / "leaderboard.png"
            plt.savefig(path, dpi=150)
            plt.close()
            return str(path)
        else:
            plt.show()
            return None

    def plot_style_radar(self, save: bool = True) -> Optional[str]:
        """Create radar charts showing playing styles."""
        all_metrics = self.metrics.compute_all_metrics()

        if not all_metrics:
            print("No data to plot")
            return None

        # Metrics to show on radar
        categories = ["VPIP", "PFR", "Aggression", "3-Bet", "WTSD", "WSD"]
        num_vars = len(categories)

        # Compute angle for each category
        angles = [n / float(num_vars) * 2 * np.pi for n in range(num_vars)]
        angles += angles[:1]  # Complete the circle

        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))

        for player_id, m in all_metrics.items():
            # Normalize values to 0-100 scale
            values = [
                m.vpip,
                m.pfr,
                min(m.aggression_factor * 20, 100),  # Scale AF
                m.three_bet_pct,
                m.wtsd_pct,
                m.wsd_pct,
            ]
            values += values[:1]  # Complete the circle

            color = self._get_color(m.player_name)
            ax.plot(angles, values, 'o-', linewidth=2, label=m.player_name, color=color)
            ax.fill(angles, values, alpha=0.1, color=color)

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories)
        ax.set_ylim(0, 100)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        ax.set_title("Playing Style Profiles", size=14, y=1.1)

        plt.tight_layout()

        if save:
            path = self.output_dir / "style_radar.png"
            plt.savefig(path, dpi=150, bbox_inches='tight')
            plt.close()
            return str(path)
        else:
            plt.show()
            return None

    def plot_head_to_head(self, save: bool = True) -> Optional[str]:
        """Create head-to-head heatmap."""
        h2h = self.metrics.get_head_to_head()

        if not h2h:
            print("No data to plot")
            return None

        # Get all player names
        all_names = sorted(set(h2h.keys()) | {n for d in h2h.values() for n in d.keys()})

        # Create matrix
        matrix = np.zeros((len(all_names), len(all_names)))
        for i, p1 in enumerate(all_names):
            for j, p2 in enumerate(all_names):
                if p1 in h2h and p2 in h2h[p1]:
                    matrix[i, j] = h2h[p1][p2]

        fig, ax = plt.subplots(figsize=(10, 8))

        im = ax.imshow(matrix, cmap='YlOrRd')

        # Labels
        ax.set_xticks(np.arange(len(all_names)))
        ax.set_yticks(np.arange(len(all_names)))
        ax.set_xticklabels(all_names, rotation=45, ha='right')
        ax.set_yticklabels(all_names)

        # Add values
        for i in range(len(all_names)):
            for j in range(len(all_names)):
                if i != j:
                    text = ax.text(j, i, int(matrix[i, j]),
                                   ha="center", va="center", color="black")

        ax.set_title("Head-to-Head Wins (Row beat Column)")
        fig.colorbar(im, ax=ax, label="Wins")

        plt.tight_layout()

        if save:
            path = self.output_dir / "head_to_head.png"
            plt.savefig(path, dpi=150)
            plt.close()
            return str(path)
        else:
            plt.show()
            return None

    def plot_chip_trajectories(self, tournament_id: str = None, save: bool = True) -> Optional[str]:
        """Plot chip counts over hands for a tournament."""
        # This would require hand-by-hand chip tracking
        # For now, placeholder
        print("Chip trajectory plotting requires additional data collection")
        return None

    def generate_all_plots(self) -> list[str]:
        """Generate all visualization plots."""
        paths = []

        path = self.plot_leaderboard()
        if path:
            paths.append(path)
            print(f"Created: {path}")

        path = self.plot_style_radar()
        if path:
            paths.append(path)
            print(f"Created: {path}")

        path = self.plot_head_to_head()
        if path:
            paths.append(path)
            print(f"Created: {path}")

        return paths

    def print_summary_report(self):
        """Print a text summary of tournament results."""
        leaderboard = self.metrics.get_leaderboard()
        profiles = self.metrics.get_style_profiles()

        if not leaderboard:
            print("No tournament data found.")
            return

        print("\n" + "=" * 60)
        print("LLM POKER TOURNAMENT RESULTS")
        print("=" * 60)

        print("\n📊 LEADERBOARD\n")
        print(f"{'Rank':<6}{'Player':<20}{'Wins':<8}{'Win%':<8}{'Avg Place':<10}")
        print("-" * 52)

        for i, p in enumerate(leaderboard, 1):
            print(f"{i:<6}{p['player_name']:<20}{p['tournament_wins']:<8}"
                  f"{p['win_rate']:.1f}%{'':<3}{p['avg_placement']:.2f}")

        print("\n🎯 PLAYING STYLES\n")
        for name, profile in profiles.items():
            print(f"{name}: {profile['style']}")
            print(f"  VPIP: {profile['vpip']:.1f}% | "
                  f"PFR: {profile['pfr']:.1f}% | "
                  f"AF: {profile['aggression_factor']:.2f}")

        print("\n📈 DETAILED METRICS\n")
        print(f"{'Player':<20}{'VPIP':<8}{'PFR':<8}{'AF':<8}{'3Bet%':<8}{'WTSD%':<8}{'WSD%':<8}")
        print("-" * 68)

        for p in leaderboard:
            print(f"{p['player_name']:<20}"
                  f"{p['vpip']:.1f}%{'':<3}"
                  f"{p['pfr']:.1f}%{'':<3}"
                  f"{p['aggression_factor']:.2f}{'':<4}"
                  f"{p['three_bet_pct']:.1f}%{'':<3}"
                  f"{p['wtsd_pct']:.1f}%{'':<3}"
                  f"{p['wsd_pct']:.1f}%")

        print("\n⚡ PERFORMANCE\n")
        print(f"{'Player':<20}{'Avg Latency':<15}{'Error Rate':<12}")
        print("-" * 47)

        for p in leaderboard:
            print(f"{p['player_name']:<20}"
                  f"{p['avg_latency_ms']:.0f}ms{'':<9}"
                  f"{p['error_rate']:.2f}%")

        print("\n" + "=" * 60)
