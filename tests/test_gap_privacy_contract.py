from test_advisor_workflow import K1, K2, OTHER, PATH1, PATH2, WorkflowCase, _today

from learnguard_backend.db.entities import MLPrediction


class TestFeedbackPrivacy(WorkflowCase):
    def test_deferral_is_scoped_to_prediction_run(self) -> None:
        self.assign()
        url = PATH1 + "/deferrals"
        self.advisor.post(url, json={"reason_code": "overloaded"})
        self.assertEqual(len(self.advisor.get("/priority-list").json()["items"]), 1)
        self.advisor.post(url, json={"reason_code": "not_needed"})
        self.assertEqual(self.advisor.get("/priority-list").json()["items"], [])
        with self.factory.begin() as session:
            prediction = session.get(MLPrediction, K1)
            assert prediction is not None
            prediction.run_id = "new-run"
        self.assertEqual(len(self.advisor.get("/priority-list").json()["items"]), 1)

    def test_transferred_case_reports_current_owner(self) -> None:
        self.assign()
        created = self.advisor.post(PATH1 + "/interventions", json={
            "channel": "email", "status": "planned", "follow_up_date": str(_today()),
        }).json()
        self.assign(advisor_id=OTHER)
        follow_up = self.other.get("/follow-ups").json()["items"][0]
        self.assertEqual(follow_up["owner_id"], OTHER)
        self.assertEqual(follow_up["advisor_id"], created["advisor_id"])

    def test_advisor_feedback_responses_hide_model_scores(self) -> None:
        self.assign()
        self.assign(K2)
        responses = [
            self.advisor.post(PATH1 + "/deferrals", json={"reason_code": "not_needed"}),
            self.advisor.get(PATH1 + "/deferrals"),
            self.advisor.post(PATH2 + "/manual-flags"),
            self.advisor.get(PATH2 + "/manual-flags"),
        ]
        for response in responses:
            self.assertIn(response.status_code, (200, 201))
            self.assertNotIn('"risk_score"', response.text)
            self.assertNotIn('"threshold"', response.text)


class TestManualCaseSource(WorkflowCase):
    def test_intervention_responses_identify_manual_source(self) -> None:
        self.assign()
        response = self.advisor.post(PATH1 + "/interventions", json={
            "channel": "email", "status": "planned", "follow_up_date": str(_today()),
            "source": "manual",
        })
        self.assertEqual(response.status_code, 201)
        case = response.json()
        self.assertEqual(case["source"], "manual")
        self.assertEqual(self.advisor.get(PATH1 + "/interventions").json()["items"][0]["source"], "manual")
        self.assertEqual(self.advisor.get("/follow-ups").json()["items"][0]["source"], "manual")
        updated = self.advisor.put(f"{PATH1}/interventions/{case['intervention_id']}", json={"status": "contacted"})
        self.assertEqual(updated.json()["source"], "manual")
