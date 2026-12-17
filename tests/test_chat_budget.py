"""Regression for Vietnamese prompts exceeding the estimated input budget."""
import unittest
from unittest.mock import patch
from learnguard_backend.services.chat import fit_messages_to_budget, ChatInputTooLong
from learnguard_backend.services.chat_context import format_system_message
from learnguard_backend.services.llm import LiteLLMClient


class ChatBudgetTests(unittest.TestCase):
    def setUp(self):
        self.client=LiteLLMClient('test/model',max_input_tokens=200)
        self.counter=patch.object(self.client,'count_input_tokens',side_effect=lambda messages:sum(len(m['content']) for m in messages))
        self.counter.start();self.addCleanup(self.counter.stop)

    def test_compacts_system_before_dropping_history_and_preserves_question(self):
        original=[{'role':'system','content':'x'*180},{'role':'user','content':'old'}, {'role':'assistant','content':'answer'},{'role':'user','content':'question'}]
        result=fit_messages_to_budget(original,self.client,lambda:'required instructions')
        self.assertLessEqual(self.client.count_input_tokens(result),200)
        self.assertEqual(result[-1],original[-1])
        self.assertEqual(len(result),len(original))
        self.assertEqual(original[0]['content'],'x'*180)

    def test_drops_old_pairs_but_never_required_system_or_current_question(self):
        original=[{'role':'system','content':'rules'*10},{'role':'user','content':'x'*100},{'role':'assistant','content':'y'*100},{'role':'user','content':'question'}]
        result=fit_messages_to_budget(original,self.client)
        self.assertEqual(result,[original[0],original[-1]])

    def test_rejects_oversized_required_input_without_slicing_instructions(self):
        original=[{'role':'system','content':'x'*200},{'role':'user','content':'question'}]
        with self.assertRaises(ChatInputTooLong):fit_messages_to_budget(original,self.client)
        self.assertEqual(original[0]['content'],'x'*200)

    def test_compact_context_preserves_raw_values_signals_and_rules(self):
        prediction={'student_key':'demo','status':'scored','risk_score':.9,'uncertainty':.2,'cutoff_day':27,'features':{'n_clicks_before_cutoff':12},'top_signals':[{'feature_name':'n_clicks_before_cutoff','contribution':.2,'direction':'increases_risk','observed_value':12}]}
        context={'prediction':prediction,'guidelines':None,'activity':None}
        full=format_system_message(context,'REQUIRED SAFETY RULES',intent='why_risk')
        compact=format_system_message(context,'REQUIRED SAFETY RULES',intent='why_risk',compact=True)
        self.assertTrue(compact.startswith('REQUIRED SAFETY RULES'))
        self.assertIn('"n_clicks_before_cutoff":12',compact)
        self.assertIn('"feature_name":"n_clicks_before_cutoff"',compact)
        self.assertLess(len(compact),len(full))
        self.assertEqual(context['prediction'],prediction)
