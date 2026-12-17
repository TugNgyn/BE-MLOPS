import json

from test_advisor_workflow import K1, K2, PATH1, WorkflowCase


class GapContracts(WorkflowCase):
    def test_unassigned_scope_and_pages(self):
        self.assign()
        for client in (self.advisor, self.manager):
            self.assertEqual(client.get('/assignments/unassigned').status_code, 403)
        body = self.admin.get('/assignments/unassigned', params={'limit': 1}).json()
        self.assertEqual(body['total'], 1)
        self.assertEqual(body['items'], [dict(zip(('code_module', 'code_presentation', 'student_key'), K2))])
        self.assertEqual(self.admin.get('/assignments/unassigned', params={'code_module': 'AAA'}).json()['total'], 0)
        self.assertEqual(self.admin.get('/assignments/unassigned', params={'offset': 1}).json()['items'], [])

    def test_feedback_summary_counts_and_scope(self):
        self.assign()
        self.advisor.post(PATH1 + '/deferrals', json={'reason_code': 'overloaded'})
        self.assign(K2)
        self.assertEqual(self.advisor.post('/predictions/' + '/'.join(K2) + '/manual-flags').status_code, 201)
        body = self.admin.get('/feedback/summary').json()
        self.assertEqual(body['deferrals']['total'], 1)
        self.assertEqual(body['deferrals']['by_reason']['overloaded'], 1)
        self.assertEqual(body['manual_flags']['total'], 1)
        self.assertEqual(self.admin.get('/feedback/summary', params={'code_module': 'AAA'}).json()['deferrals']['total'], 0)

    def test_audit_filters(self):
        self.assign()
        body = self.admin.get('/audit-logs', params={'user_id': 1, 'student_key': K1[2], 'from': '2020-01-01T00:00:00Z', 'to': '2030-01-01T00:00:00Z'}).json()
        self.assertEqual(body['total'], 1)
        self.assertEqual(self.admin.get('/audit-logs', params={'student_key': K1[2], 'offset': 1}).json()['logs'], [])
        self.assertEqual(self.admin.get('/audit-logs', params={'student_key': K1[2], 'user_id': 2}).json()['total'], 0)
        self.assertEqual(self.admin.get('/audit-logs', params={'student_key': K1[2], 'to': '2020-01-01T00:00:00Z'}).json()['total'], 0)

    def test_feedback_report(self):
        import tempfile
        from pathlib import Path
        self.assertFalse(self.admin.get('/feedback/report').json()['available'])
        self.assertEqual(self.advisor.get('/feedback/report').status_code, 403)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'report.json'
            path.write_text(json.dumps({'schema_version': 'feedback-report.v1', 'min_group_size': 10, 'notes': [], 'models': []}))
            client = self.client(1, 'admin', monitoring_feedback_report=str(path))
            self.assertEqual(client.get('/feedback/report').json()['schema_version'], 'feedback-report.v1')
            path.write_text('{')
            self.assertEqual(client.get('/feedback/report').json()['reason'], 'invalid_file')
