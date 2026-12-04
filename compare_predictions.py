#!/usr/bin/env python3
"""
Compare two prediction models against actual GW results.
Computes MAE, RMSE, correlation, top-10 accuracy, and per-position breakdown.
"""

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


def pearson_correlation(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Pearson correlation coefficient."""
    x_mean = np.mean(x)
    y_mean = np.mean(y)
    numerator = np.sum((x - x_mean) * (y - y_mean))
    denominator = np.sqrt(np.sum((x - x_mean)**2) * np.sum((y - y_mean)**2))
    return numerator / denominator if denominator != 0 else 0.0


def load_json(path: str) -> Any:
    with open(path) as f:
        return json.load(f)


def compare_models(gw: int, season: str = "2026-27") -> dict:
    """Compare two models for a gameweek against actual results."""
    
    base = Path(__file__).parent
    pred_file = base / "predictions" / f"gw_{gw}.json"
    pred_ffpundit_file = base / "predictions" / f"gw_{gw}_ffpundit.json"
    actual_file = base / "data" / "raw" / season / "players" / f"gw_{gw}.json"
    
    if not actual_file.exists():
        raise FileNotFoundError(f"Actual results not found: {actual_file}")
    if not pred_file.exists():
        raise FileNotFoundError(f"Predictions not found: {pred_file}")
    if not pred_ffpundit_file.exists():
        raise FileNotFoundError(f"FFPundit predictions not found: {pred_ffpundit_file}")
    
    # Load data
    pred_data = load_json(pred_file)
    pred_ffpundit_data = load_json(pred_ffpundit_file)
    actual_data = load_json(actual_file)
    
    # Build lookup: player_id -> actual_points
    actual_points = {p["player_id"]: p["total_points"] for p in actual_data}
    
    # Build lookup: player_id -> (position, web_name)
    pred_meta = {}
    for p in pred_data["players"]:
        pred_meta[p["id"]] = {
            "position": p["position"],
            "web_name": p["web_name"],
            "pred_points": p["pred_total_points"],
        }
    
    # Align predictions with actuals
    comparison = []
    for p in pred_data["players"]:
        player_id = p["id"]
        if player_id not in actual_points:
            continue
        
        # Find ffpundit prediction for same player
        ffpundit_pred = next(
            (fp for fp in pred_ffpundit_data["players"] if fp["id"] == player_id),
            None,
        )
        if not ffpundit_pred:
            continue
        
        actual = actual_points[player_id]
        comparison.append({
            "player_id": player_id,
            "web_name": p["web_name"],
            "position": p["position"],
            "actual_points": actual,
            "model_pred": float(p["pred_total_points"]),
            "ffpundit_pred": float(ffpundit_pred["pred_total_points"]),
        })
    
    # Calculate errors
    for c in comparison:
        c["model_error"] = c["model_pred"] - c["actual_points"]
        c["ffpundit_error"] = c["ffpundit_pred"] - c["actual_points"]
    
    # Aggregate metrics
    actual_arr = np.array([c["actual_points"] for c in comparison])
    model_pred_arr = np.array([c["model_pred"] for c in comparison])
    ffpundit_pred_arr = np.array([c["ffpundit_pred"] for c in comparison])
    
    model_error_arr = np.array([c["model_error"] for c in comparison])
    ffpundit_error_arr = np.array([c["ffpundit_error"] for c in comparison])
    
    metrics = {
        "gw": gw,
        "season": season,
        "total_players": len(comparison),
        "models": {
            "model": {
                "mae": float(np.mean(np.abs(model_error_arr))),
                "rmse": float(np.sqrt(np.mean(model_error_arr**2))),
                "correlation": float(pearson_correlation(actual_arr, model_pred_arr)),
            },
            "ffpundit": {
                "mae": float(np.mean(np.abs(ffpundit_error_arr))),
                "rmse": float(np.sqrt(np.mean(ffpundit_error_arr**2))),
                "correlation": float(pearson_correlation(actual_arr, ffpundit_pred_arr)),
            },
        },
        "head_to_head": {},
        "per_position": {},
        "top_10_accuracy": {},
        "worst_misses": {},
    }
    
    # Head-to-head: who was more accurate
    model_wins = sum(1 for c in comparison if abs(c["model_error"]) < abs(c["ffpundit_error"]))
    ffpundit_wins = sum(1 for c in comparison if abs(c["ffpundit_error"]) < abs(c["model_error"]))
    ties = len(comparison) - model_wins - ffpundit_wins
    
    metrics["head_to_head"] = {
        "model_wins": model_wins,
        "ffpundit_wins": ffpundit_wins,
        "ties": ties,
        "model_win_rate": round(model_wins / len(comparison), 3),
        "ffpundit_win_rate": round(ffpundit_wins / len(comparison), 3),
    }
    
    # Per-position breakdown
    positions = set(c["position"] for c in comparison)
    for pos in sorted(positions):
        pos_data = [c for c in comparison if c["position"] == pos]
        pos_actual = np.array([c["actual_points"] for c in pos_data])
        pos_model_pred = np.array([c["model_pred"] for c in pos_data])
        pos_ffpundit_pred = np.array([c["ffpundit_pred"] for c in pos_data])
        pos_model_error = pos_model_pred - pos_actual
        pos_ffpundit_error = pos_ffpundit_pred - pos_actual
        
        metrics["per_position"][pos] = {
            "count": len(pos_data),
            "model": {
                "mae": float(np.mean(np.abs(pos_model_error))),
                "rmse": float(np.sqrt(np.mean(pos_model_error**2))),
            },
            "ffpundit": {
                "mae": float(np.mean(np.abs(pos_ffpundit_error))),
                "rmse": float(np.sqrt(np.mean(pos_ffpundit_error**2))),
            },
        }
    
    # Top-10 accuracy: were top 10 predicted players in top 10 actual?
    top_10_actual = sorted(comparison, key=lambda x: x["actual_points"], reverse=True)[:10]
    top_10_model = sorted(comparison, key=lambda x: x["model_pred"], reverse=True)[:10]
    top_10_ffpundit = sorted(comparison, key=lambda x: x["ffpundit_pred"], reverse=True)[:10]
    
    # Player IDs of top 10
    top_10_actual_ids = {p["player_id"] for p in top_10_actual}
    top_10_model_ids = {p["player_id"] for p in top_10_model}
    top_10_ffpundit_ids = {p["player_id"] for p in top_10_ffpundit}
    
    metrics["top_10_accuracy"] = {
        "model_correct": len(top_10_model_ids & top_10_actual_ids),
        "ffpundit_correct": len(top_10_ffpundit_ids & top_10_actual_ids),
        "model_top_10": [
            {
                "player_id": p["player_id"],
                "web_name": p["web_name"],
                "predicted": p["model_pred"],
                "actual": p["actual_points"],
            }
            for p in sorted(comparison, key=lambda x: x["model_pred"], reverse=True)[:10]
        ],
        "ffpundit_top_10": [
            {
                "player_id": p["player_id"],
                "web_name": p["web_name"],
                "predicted": p["ffpundit_pred"],
                "actual": p["actual_points"],
            }
            for p in sorted(comparison, key=lambda x: x["ffpundit_pred"], reverse=True)[:10]
        ],
    }
    
    # Worst misses: biggest absolute errors
    metrics["worst_misses"] = {
        "model": [
            {
                "player_id": p["player_id"],
                "web_name": p["web_name"],
                "position": p["position"],
                "predicted": p["model_pred"],
                "actual": p["actual_points"],
                "error": round(p["model_error"], 2),
            }
            for p in sorted(comparison, key=lambda x: abs(x["model_error"]), reverse=True)[:5]
        ],
        "ffpundit": [
            {
                "player_id": p["player_id"],
                "web_name": p["web_name"],
                "position": p["position"],
                "predicted": p["ffpundit_pred"],
                "actual": p["actual_points"],
                "error": round(p["ffpundit_error"], 2),
            }
            for p in sorted(comparison, key=lambda x: abs(x["ffpundit_error"]), reverse=True)[:5]
        ],
    }
    
    return metrics


def print_report(metrics: dict) -> None:
    """Pretty-print comparison report."""
    print(f"\n{'='*70}")
    print(f"GW{metrics['gw']} ({metrics['season']}) | {metrics['total_players']} players")
    print(f"{'='*70}\n")
    
    # Summary metrics
    print("SUMMARY METRICS")
    print("-" * 70)
    for model_name in ["model", "ffpundit"]:
        m = metrics["models"][model_name]
        print(f"\n{model_name.upper()}:")
        print(f"  MAE:         {m['mae']:.3f} points/player")
        print(f"  RMSE:        {m['rmse']:.3f} points/player")
        print(f"  Correlation: {m['correlation']:.3f}")
    
    # Head-to-head
    print(f"\n{'HEAD-TO-HEAD'}")
    print("-" * 70)
    h2h = metrics["head_to_head"]
    print(f"model wins:   {h2h['model_wins']} ({h2h['model_win_rate']:.1%})")
    print(f"ffpundit wins: {h2h['ffpundit_wins']} ({h2h['ffpundit_win_rate']:.1%})")
    print(f"ties:         {h2h['ties']}")
    
    # Top 10 accuracy
    print(f"\n{'TOP 10 ACCURACY'}")
    print("-" * 70)
    t10 = metrics["top_10_accuracy"]
    print(f"model:   {t10['model_correct']}/10 in actual top 10")
    print(f"ffpundit: {t10['ffpundit_correct']}/10 in actual top 10")
    
    # Per-position
    print(f"\n{'PER-POSITION BREAKDOWN'}")
    print("-" * 70)
    print(f"{'Position':<10} {'Count':<8} {'Model MAE':<12} {'FFPundit MAE':<12}")
    print("-" * 70)
    for pos in sorted(metrics["per_position"].keys()):
        pp = metrics["per_position"][pos]
        print(
            f"{pos:<10} {pp['count']:<8} "
            f"{pp['model']['mae']:<12.3f} {pp['ffpundit']['mae']:<12.3f}"
        )
    
    # Worst misses
    print(f"\n{'WORST MISSES - MODEL'}")
    print("-" * 70)
    for miss in metrics["worst_misses"]["model"]:
        print(
            f"{miss['web_name']:<15} ({miss['position']}) "
            f"pred: {miss['predicted']:.2f}, actual: {miss['actual']:.0f}, "
            f"error: {miss['error']:+.2f}"
        )
    
    print(f"\n{'WORST MISSES - FFPUNDIT'}")
    print("-" * 70)
    for miss in metrics["worst_misses"]["ffpundit"]:
        print(
            f"{miss['web_name']:<15} ({miss['position']}) "
            f"pred: {miss['predicted']:.2f}, actual: {miss['actual']:.0f}, "
            f"error: {miss['error']:+.2f}"
        )
    
    print(f"\n{'='*70}\n")


if __name__ == "__main__":
    gw = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    metrics = compare_models(gw)
    print_report(metrics)
    
    # Save to predictions/
    output_file = Path(__file__).parent / "predictions" / f"gw_{gw}_comparison.json"
    with open(output_file, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved to {output_file}")
