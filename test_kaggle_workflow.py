"""Submission boundary tests; never access Kaggle or consume submission quota."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import kaggle_workflow as workflow
from kaggle_workflow import failed_before_upload, validate_submission


class SubmissionValidationTests(unittest.TestCase):
    def test_daily_reset_does_not_restore_the_campaign_budget(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(workflow, "ROOT", Path(temp)):
            policy = Path(temp)/"reports/online_iteration_d14/authorization.json"
            policy.parent.mkdir(parents=True)
            policy.write_text('{"competition":"spaceship-titanic","baseline_total":232,"maximum_new_submissions":10}')
            workflow.check_allowance(dict(numTotal=241, numAllowedNow=1))
            with self.assertRaisesRegex(ValueError, "Official submission allowance"):
                workflow.check_allowance(dict(numTotal=241, numAllowedNow=0))
            folder = Path(temp)/"artifacts/trial"
            folder.mkdir(parents=True)
            (folder/"selection.json").write_text('{"version":"test"}')
            with (
                patch.object(workflow, "validate_submission", return_value=dict(sha256="test", rows=4277)),
                patch.object(workflow, "submission_limits", return_value=dict(numTotal=242, numAllowedNow=10)),
                patch.object(workflow.subprocess, "check_output", side_effect=["", "revision"]),
                patch.object(workflow.subprocess, "run", side_effect=AssertionError("unexpected CLI call")),
                self.assertRaisesRegex(ValueError, "ten-attempt campaign"),
            ):
                workflow.submit("trial", 0)
            self.assertFalse((Path(temp)/"reports/trial/online_attempts").exists())

    def test_only_initial_link_failure_can_restart(self):
        text = ("HTTPSConnectionPool(host='api.kaggle.com', port=443): Max retries exceeded with url: "
                "/v1/competitions.CompetitionApiService/StartSubmissionUpload (Caused by SSLError('EOF'))")
        self.assertTrue(failed_before_upload(text + '\n'))
        for other in (text.replace('StartSubmissionUpload', 'CreateSubmission'), '100%\n' + text,
                      text + '\nSubmission ref: 123', 'Connection reset'):
            self.assertFalse(failed_before_upload(other))

    def check_csv(self, body):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root/'test.csv').write_text('PassengerId\n0001_01\n0002_01\n')
            (root/'submission.csv').write_text(body)
            return validate_submission(root/'submission.csv', root/'test.csv', expected_rows=2)

    def test_valid_booleans(self):
        self.assertTrue(self.check_csv('PassengerId,Transported\n0001_01,True\n0002_01,False\n')['valid'])

    def test_reject_wrong_id_order(self):
        with self.assertRaises(ValueError):
            self.check_csv('PassengerId,Transported\n0002_01,True\n0001_01,False\n')

    def test_reject_probabilities_and_missing_labels(self):
        for label in ['0.8', '', 'NaN', '1']:
            with self.subTest(label=label), self.assertRaises(ValueError):
                self.check_csv(f'PassengerId,Transported\n0001_01,{label}\n0002_01,False\n')

    def test_reject_wrong_schema(self):
        with self.assertRaises(ValueError):
            self.check_csv('PassengerId,prediction\n0001_01,True\n0002_01,False\n')


if __name__ == '__main__':
    unittest.main()
