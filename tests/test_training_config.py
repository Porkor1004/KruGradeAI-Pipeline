import json
import tempfile
import unittest
from pathlib import Path


class TrainingConfigTests(unittest.TestCase):
    def test_env_role_switch_and_precedence(self):
        from krugradeai.training_config import load_training_config
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / '.env').write_text('GRADER_MODEL=dotenv-model\nMAX_LLM_CALLS=40\n')
            (root / 'train.json').write_text(json.dumps({'models': {'grader': 'file-model'}}))
            cfg = load_training_config(root / 'train.json', env={'REFINER_MODEL': 'process-model'})
            self.assertEqual(cfg.models.grader, 'file-model')
            self.assertEqual(cfg.models.refiner, 'process-model')
            self.assertEqual(cfg.max_calls, 40)

    def test_retry_and_invalid_model_rejected(self):
        from krugradeai.training_config import load_training_config
        for env in ({'AUTO_RETRY': 'true'}, {'GRADER_MODEL': '--bad'}, {'MAX_LLM_CALLS': '0'}):
            with self.subTest(env=env), self.assertRaises(ValueError):
                load_training_config(env=env)

    def test_unsupported_model_is_distinct(self):
        from krugradeai.codex_provider import _process_error
        self.assertEqual(_process_error(1, 'The model gpt-example does not exist').stage, 'unsupported_model')

    def test_workspace_routing_network_failure_is_environment(self):
        from krugradeai.codex_provider import _process_error
        self.assertEqual(_process_error(1, 'workspace routing discovery failed').stage, 'environment')
