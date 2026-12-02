"""Capture the competition leader, account standing and official submission allowance."""
import json
from datetime import datetime, timezone
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.competitions.types.competition_api_service import ApiListSubmissionsRequest
from kagglesdk.competitions.types.competition_enums import SubmissionGroup

ROOT = Path(__file__).resolve().parent
COMPETITION = "spaceship-titanic"


def scored_history(api):
    request = ApiListSubmissionsRequest()
    request.competition_name = COMPETITION
    request.group = SubmissionGroup.SUBMISSION_GROUP_ALL
    request.page_size = 100
    history = {}
    with api.build_kaggle_client() as client:
        while True:
            page = client.competitions.competition_api_client.list_submissions(request)
            history.update({str(row.ref): float(row.public_score) for row in page.submissions if row.public_score})
            if not page.next_page_token:
                return history
            request.page_token = page.next_page_token


def main():
    api = KaggleApi()
    api.authenticate()
    card = next(c for c in api.competitions_list(search=COMPETITION).competitions
                if c.url == f"https://www.kaggle.com/competitions/{COMPETITION}")
    scores = api.competition_leaderboard_view(COMPETITION, page_size=3)
    history = scored_history(api)
    assert history["59199611"] == .82651
    best = max(history.values())
    limits = json.loads(str(api.competition_get_submission_limits(COMPETITION)))
    snapshot = dict(observed_at=datetime.now(timezone.utc).isoformat(), competition=COMPETITION,
                    account_rank=card.user_rank, teams=card.team_count,
                    best_public_score=best, scored_submissions=len(history), primary_anchor_ref="59199611",
                    leaders=[dict(team=row.team_name, score=float(row.score)) for row in scores][:3],
                    submissions_available=limits["numAllowedNow"])
    assert len(snapshot["leaders"]) == 3
    output = ROOT / "reports/rank_first/official.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(snapshot, indent=2, ensure_ascii=False) + "\n")
    print(output.read_text())


if __name__ == "__main__":
    main()
