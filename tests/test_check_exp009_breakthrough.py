import unittest

from scripts.check_exp009_breakthrough import evaluate


class CheckExp009BreakthroughTests(unittest.TestCase):
    def test_breakthrough_candidate_requires_student_beating_controls_and_route_gate(self):
        summary = {
            'rows': [
                {
                    'name': 'student_teacher_distilled_frozen',
                    'accuracy': 0.9,
                    'exact_match': 0.8,
                    'beats_best_control_accuracy': True,
                    'beats_best_control_exact': True,
                    'student_uses_parser_route_target': False,
                    'route_f1': 0.95,
                    'route_exact_event_set_match': 0.7,
                }
            ]
        }
        decision = evaluate(summary, min_route_f1=0.9, min_route_exact=0.5)
        self.assertTrue(decision['ok'])
        self.assertEqual(decision['status'], 'BREAKTHROUGH_CANDIDATE')

    def test_no_breakthrough_when_route_gate_fails_or_student_used_parser(self):
        summary = {
            'rows': [
                {
                    'name': 'student_teacher_distilled_frozen',
                    'accuracy': 0.9,
                    'exact_match': 0.8,
                    'beats_best_control_accuracy': True,
                    'beats_best_control_exact': True,
                    'student_uses_parser_route_target': True,
                    'route_f1': 0.2,
                    'route_exact_event_set_match': 0.1,
                }
            ]
        }
        decision = evaluate(summary, min_route_f1=0.9)
        self.assertFalse(decision['ok'])
        self.assertEqual(decision['status'], 'NO_BREAKTHROUGH')
        self.assertIn('student used parser route_target', decision['reason'])
        self.assertIn('route_f1 below threshold', decision['reason'])


if __name__ == '__main__':
    unittest.main()
