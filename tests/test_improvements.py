"""Regression tests for authorization, grounding and LLM observability."""
import json
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from learnguard_backend.api.app import _cited_evidence, _overall_status
from learnguard_backend.services.briefs import AdvisorBriefService, brief_prompt
from learnguard_backend.services.chat import AdvisorChatService

SECRET = 'test-secret-for-jwt-not-for-deployment-123456'

class LLMContractTests(unittest.TestCase):
    def test_runner_does_not_expose_dsn_and_respects_output_directory(self):
        from learnguard_backend.api import eval_runner
        with patch.object(eval_runner.subprocess, 'run', return_value=SimpleNamespace(returncode=0, stderr='')) as run:
            eval_runner._subprocess_runner({'ml_repo_dir': '/tmp/ml', 'evaluations_dir': '/tmp/custom-reports',
                'pg_dsn': 'postgresql://private-test-dsn'}, 'test-run')
        argv = run.call_args.args[0]
        self.assertNotIn('postgresql://private-test-dsn', argv)
        self.assertEqual(argv[argv.index('--evaluations-dir') + 1], '/tmp/custom-reports')
        self.assertEqual(run.call_args.kwargs['env']['LEARNGUARD_PG_DSN'], 'postgresql://private-test-dsn')

    def test_shared_guidelines_and_canonical_citation(self):
        prompt, provenance = brief_prompt()
        self.assertIn('HƯỚNG DẪN CỐ VẤN', prompt)
        self.assertIn('nhân quả', prompt)
        self.assertEqual(len(provenance['guidelines_sha256']), 64)
        fake = SimpleNamespace(complete=lambda *a, **k: SimpleNamespace(content=json.dumps({
            'summary': 'Summary', 'reasons': [{'text': 'Low clicks', 'evidence_features': ['clicks__n_clicks_before_cutoff']}],
            'support_suggestions': ['Review'], 'limitations': ['Day 27']})))
        result = AdvisorBriefService(fake).generate('x', {'features': {'n_clicks_before_cutoff': 0},
            'top_signals': [{'feature_name': 'clicks__n_clicks_before_cutoff', 'contribution': .3}]})
        citation = _cited_evidence(result)[0]
        self.assertEqual(citation['feature_name'], citation['raw_feature_name'])
        self.assertNotEqual(citation['display_name'], citation['feature_name'])
        self.assertEqual(result.provenance, provenance)

    def test_chat_records_success_and_provider_failure(self):
        records = []
        fake = Mock()
        fake.complete.return_value = SimpleNamespace(content='Hello', model='test', latency_ms=3,
            cost_usd=.001, usage=SimpleNamespace(total_tokens=5, prompt_tokens=2, completion_tokens=3))
        service = AdvisorChatService(fake)
        service.reply(1, 'Xin chào', [], {}, on_call=records.append)
        self.assertEqual(records[0].status, 'ok')
        self.assertEqual(records[0].cost_usd, .001)
        fake.complete.side_effect = RuntimeError('offline')
        service.reply(1, 'Xin chào', [], {}, on_call=records.append)
        self.assertEqual(records[1].status, 'api_error')

    def test_all_skipped_is_not_pass(self):
        self.assertEqual(_overall_status({'total': 9, 'skipped': 9}), 'skipped')
