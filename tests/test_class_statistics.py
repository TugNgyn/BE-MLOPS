"""Independent cohort arithmetic, time boundaries, missing values and API access."""
import csv
import json
import tempfile
import unittest
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient
from learnguard_backend.api.app import create_app
from learnguard_backend.db.entities import AdvisorAssignment, User, AuditLog
from learnguard_backend.services.class_statistics import build_class_statistics, ClassNotFound
from learnguard_backend.settings import BackendSettings
from dev_settings import dev_settings
from test_ai_failure_controls import _sqlite_factory


class ClassStatisticsTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.tables = {
            'studentRegistration.csv': [
                ['code_module', 'code_presentation', 'id_student', 'date_registration', 'date_unregistration'],
                ['AAA', '2014B', 1, -5, ''], ['AAA', '2014B', 2, '', ''],
                ['AAA', '2014B', 3, -5, 27], ['AAA', '2014B', 4, 28, ''],
                ['AAA', '2014B', 5, -5, 28], ['BBB', '2014B', 1, -5, ''],
            ],
            'studentVle.csv': [
                ['code_module', 'code_presentation', 'id_student', 'id_site', 'date', 'sum_click'],
                ['AAA', '2014B', 1, 1, -20, 10], ['AAA', '2014B', 1, 1, -14, 3],
                ['AAA', '2014B', 1, 1, 0, 4], ['AAA', '2014B', 1, 2, 0, 6],
                ['AAA', '2014B', 1, 1, 14, 20], ['AAA', '2014B', 1, 1, 27, 0],
                ['AAA', '2014B', 1, 1, 28, 999], ['AAA', '2014B', 2, 1, 7, 30],
                ['AAA', '2014B', 2, 1, 21, 10], ['AAA', '2014B', 3, 1, 0, 900],
                ['AAA', '2014B', 4, 1, 0, 900], ['BBB', '2014B', 1, 1, 0, 300],
            ],
            'assessments.csv': [
                ['code_module', 'code_presentation', 'id_assessment', 'date'],
                ['AAA', '2014B', 10, 10], ['AAA', '2014B', 11, 24],
                ['AAA', '2014B', 12, 28], ['AAA', '2014B', 13, ''], ['BBB', '2014B', 14, 10],
            ],
            'studentAssessment.csv': [
                ['id_assessment', 'id_student', 'date_submitted', 'score'],
                [10, 1, 9, 40], [11, 1, 24, 80], [10, 2, 11, 90],
                [11, 2, 28, 999], [12, 2, 12, 999], [13, 2, 12, 999], [14, 1, 9, 999],
            ],
        }
        self.write_tables()

    def write_tables(self, quoting=csv.QUOTE_ALL):
        for name, rows in self.tables.items():
            with (self.root / name).open('w', newline='') as handle:
                csv.writer(handle, quoting=quoting).writerows(rows)

    def test_all_active_enrollments_and_missing_values(self):
        result = build_class_statistics(self.root, 'AAA', '2014B')
        self.assertEqual(result['student_count'], 3)
        self.assertTrue(result['includes_current_student'])
        metrics = result['metrics']
        self.assertAlmostEqual(metrics['total_clicks']['mean'], 83 / 3)
        self.assertAlmostEqual(metrics['active_days']['mean'], 4 / 3)
        self.assertAlmostEqual(metrics['clicks_weeks_1_2']['mean'], 40 / 3)
        self.assertEqual(metrics['clicks_weeks_3_4']['mean'], 10)
        self.assertEqual(metrics['submitted_assignments']['mean'], 1)
        self.assertEqual(metrics['average_score'], {'mean': 75, 'sample_size': 2, 'missing_count': 1})
        self.assertEqual(metrics['days_since_last_activity'], {'mean': 9.5, 'sample_size': 2, 'missing_count': 1})
        self.assertEqual([p['day'] for p in result['daily']], list(range(-14, 28)))
        self.assertEqual(result['daily'][0]['mean_clicks'], 1)
        self.assertEqual(result['daily'][-1]['mean_clicks'], 0)

    def test_unquoted_csv_and_source_changes_invalidate_cache(self):
        self.write_tables(csv.QUOTE_MINIMAL)
        self.assertEqual(build_class_statistics(self.root, 'AAA', '2014B')['metrics']['average_score']['mean'], 75)
        with (self.root / 'studentAssessment.csv').open('a', newline='') as handle:
            csv.writer(handle).writerow([10, 5, 10, 100])
        self.assertAlmostEqual(build_class_statistics(self.root, 'AAA', '2014B')['metrics']['average_score']['mean'], 250 / 3)

    def test_empty_metrics_are_null_not_zero(self):
        result = build_class_statistics(self.root, 'AAA', '2014B', 0)
        self.assertEqual(result['metrics']['average_score'], {'mean': None, 'sample_size': 0, 'missing_count': 4})
        with self.assertRaises(ClassNotFound):
            build_class_statistics(self.root, 'ZZZ', '2014B')

    def test_authenticated_advisor_endpoint_and_route_precedence(self):
        factory = _sqlite_factory()
        self.addCleanup(factory.kw['bind'].dispose)
        with factory.begin() as session:
            session.add(User(user_id=1, email='dev@example.test', full_name='Dev', role='advisor', password_hash='!', active=True))
        settings = replace(dev_settings(database_url='sqlite://', oulad_data_dir=str(self.root)), dev_user_role='advisor')
        with patch('learnguard_backend.api.app.get_session_factory', return_value=factory):
            client = TestClient(create_app(settings))
            url = '/predictions/AAA/2014B/class-statistics'
            self.assertEqual(client.get(url).status_code, 403)
            with factory.begin() as session:
                for module in ('AAA', 'ZZZ'):
                    session.add(AdvisorAssignment(code_module=module, code_presentation='2014B', student_key='a' * 16,
                        advisor_id=1, assigned_by=1, assigned_at=datetime.now(timezone.utc)))
            response = client.get(url)
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()['metrics']['average_score']['mean'], 75)
            self.assertNotIn('id_student', response.text)
            self.assertEqual(client.get(url, params={'cutoff_day': 28}).status_code, 422)
            self.assertEqual(client.get('/predictions/ZZZ/2014B/class-statistics').status_code, 404)
            with factory() as session:
                self.assertEqual(session.query(AuditLog).filter_by(action='class_statistics').count(), 1)
            (self.root / 'studentVle.csv').unlink()
            self.assertEqual(client.get(url).status_code, 503)
        client = TestClient(create_app(BackendSettings(jwt_secret='s' * 32)))
        self.assertEqual(client.get(url).status_code, 401)
