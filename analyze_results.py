#!/usr/bin/env python3
"""
Analyze LLM Poker Tournament Results

Usage:
    python analyze_results.py                # Print summary
    python analyze_results.py --plots        # Generate plots
    python analyze_results.py --json         # Output JSON
"""
import argparse
import json
from pathlib import Path

from src.analysis.metrics import PokerMetrics
from src.analysis.visualize import PokerVisualizer


def main():
    parser = argparse.ArgumentParser(description="Analyze LLM Poker Tournament Results")
    parser.add_argument(
        "--db",
        default="data/tournaments/poker.db",
        help="Database path (default: data/tournaments/poker.db)"
    )
    parser.add_argument(
        "--plots",
        action="store_true",
        help="Generate visualization plots"
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Output results as JSON"
    )
    parser.add_argument(
        "--output-dir",
        default="data/analysis",
        help="Directory for output files"
    )

    args = parser.parse_args()

    # Check if database exists
    if not Path(args.db).exists():
        print(f"Error: Database not found at {args.db}")
        print("Run some tournaments first with: python run_tournament.py")
        return

    if args.json:
        # Output JSON
        metrics = PokerMetrics(args.db)
        leaderboard = metrics.get_leaderboard()
        profiles = metrics.get_style_profiles()
        h2h = metrics.get_head_to_head()

        output = {
            "leaderboard": leaderboard,
            "profiles": profiles,
            "head_to_head": h2h,
        }

        print(json.dumps(output, indent=2))

    elif args.plots:
        # Generate plots
        viz = PokerVisualizer(args.db, args.output_dir)
        paths = viz.generate_all_plots()

        if paths:
            print(f"\nGenerated {len(paths)} plots in {args.output_dir}/")
        else:
            print("No plots generated - check if there's tournament data")

    else:
        # Print summary report
        viz = PokerVisualizer(args.db, args.output_dir)
        viz.print_summary_report()


if __name__ == "__main__":
    main()
