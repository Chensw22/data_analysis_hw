"""Capture the competition leader, account standing and official submission allowance."""
import json
from datetime import datetime, timezone
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path(__file__).resolve().parent
COMPETITION = "spaceship-titanic"


def main():
    api = KaggleApi()
    api.authenticate()
    card = next(c for c in api.competitions_list(search=COMPETITION).competitions
                if c.url == f"https://www.kaggle.com/competitions/{COMPETITION}")
    scores = api.competition_leaderboard_view(COMPETITION, page_size=3)
    recent = list(api.competition_submissions(COMPETITION, page_size=100))
    receipt = next(row for row in recent if str(row.ref) == "59199611")
    assert float(receipt.public_score) == .82651
    best = max(float(row.public_score) for row in recent if row.public_score)
    limits = json.loads(str(api.competition_get_submission_limits(COMPETITION)))
    snapshot = dict(observed_at=datetime.now(timezone.utc).isoformat(), competition=COMPETITION,
                    account_rank=card.user_rank, teams=card.team_count,
                    best_in_recent_submissions=best, primary_anchor_ref=str(receipt.ref),
                    leaders=[dict(team=row.team_name, score=float(row.score)) for row in scores][:3],
                    submissions_available=limits.get("numAllowedNow", 0))
    assert len(snapshot["leaders"]) == 3
    output = ROOT / "reports/rank_first/official.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(snapshot, indent=2, ensure_ascii=False) + "\n")
    print(output.read_text())


if __name__ == "__main__":
    main()
