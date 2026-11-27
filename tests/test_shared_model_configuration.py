import contextlib
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from krugradeai.training_config import TrainingConfig,load_training_config
from krugradeai.evaluation_config import load_config
from krugradeai.model_configuration import create_provider,resolve_route,environment


class SharedModelTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.exe=self.root/'codex.exe';self.exe.touch()
        self.config=self.root/'train.json';self.config.write_text('{}')
        self.eval=self.root/'evaluation.json';self.eval.write_text(json.dumps(dict(dataset='unused.jsonl',split='validation',prompts=[dict(name='a',file='prompt.txt')])) )

    def test_shared_precedence(self):
        (self.root/'.env').write_text('GRADER_MODEL=dotenv\nEVALUATION_MODEL=dotenv\n')
        self.config.write_text(json.dumps({'models':{'grader':'json'}}))
        self.assertEqual(load_training_config(self.config,env={'GRADER_MODEL':'process'}).models.grader,'json')
        self.assertEqual(load_training_config(self.config,env={},overrides={'models':{'grader':'cli'}}).models.grader,'cli')
        self.assertEqual(load_config(self.eval,env={'EVALUATION_MODEL':'process'}).model,'process')
        self.assertEqual(load_config(self.eval,env={},overrides={'models':{'evaluation_grader':'cli'}}).model,'cli')

    def test_all_training_routes_matrix(self):
        for role in ('grader','reflector','refiner'):
            for model in ('gpt-6-luna','gpt-6-astra'):
                with self.subTest(role=role,model=model):
                    c=load_training_config(self.config,env={role.upper()+'_MODEL':model})
                    with patch('krugradeai.codex_provider.CodexCLIProvider') as constructor:
                        create_provider(c,role,invocation_log=self.root/'log')
                    self.assertEqual(constructor.call_args.kwargs['model'],model)
                    self.assertEqual(constructor.call_args.kwargs['role'],role)
                    self.assertTrue(constructor.call_args.kwargs['disable_cli_retries'])

    def test_evaluation_matrix(self):
        for model in ('gpt-6-luna','gpt-6-astra','custom-model'):
            with self.subTest(model=model):
                c=load_config(self.eval,env={'EVALUATION_MODEL':model})
                with patch('krugradeai.codex_provider.CodexCLIProvider') as constructor:
                    create_provider(c,'evaluation_grader',invocation_log=self.root/'log')
                self.assertEqual(constructor.call_args.kwargs['model'],model)

    def test_independent_roles(self):
        c=load_training_config(self.config,env={'EVALUATION_MODEL':'eval','REFLECTOR_MODEL':'reflect'})
        self.assertEqual(c.models.validation_grader,'eval');self.assertEqual(c.models.reflector,'reflect')
        self.assertEqual(c.models.grader,'gpt-6-luna');self.assertEqual(c.models.refiner,'gpt-6-astra')

    def test_role_settings(self):
        c=load_training_config(self.config,env={'GRADER_REASONING_EFFORT':'low','REFLECTOR_TIMEOUT_SECONDS':'27'})
        self.assertEqual(resolve_route(c,'grader').reasoning_effort,'low')
        self.assertIsNone(resolve_route(c,'refiner').reasoning_effort)
        self.assertEqual(resolve_route(c,'reflector').timeout_seconds,27)

    def test_cli_global_settings_override_role_settings(self):
        c=load_training_config(self.config,env={'GRADER_REASONING_EFFORT':'low'},overrides={'reasoning_effort':'high','timeout_seconds':90})
        self.assertEqual(resolve_route(c,'grader').reasoning_effort,'high')
        self.assertEqual(resolve_route(c,'grader').timeout_seconds,90)

    def test_unsupported_provider_and_settings(self):
        for env in ({'LLM_PROVIDER':'unknown'},{'REASONING_EFFORT':'bogus'},{'LLM_TIMEOUT_SECONDS':'0'}):
            with self.subTest(env=env),self.assertRaises(ValueError):load_training_config(self.config,env=env)
        with self.assertRaises(ValueError):TrainingConfig(role_settings={'typo':{}})

    def test_mock_provider_selection(self):
        c=TrainingConfig(runtime='schema_mock')
        self.assertEqual(type(create_provider(c,'grader',invocation_log=self.root/'log')).__name__,'SchemaMockProvider')
        with self.assertRaises(ValueError):TrainingConfig(runtime='schema_mock',reasoning_effort='high')

    def probe(self,effective=None,failure=False):
        c=TrainingConfig(executable=str(self.exe),reasoning_effort='low')
        log=self.root/'invocations.jsonl'
        provider=create_provider(c,'refiner',invocation_log=log)
        def transport(argv,**options):
            self.assertIn('model_reasoning_effort="low"',argv)
            self.assertNotIn('secret-value',str(argv))
            Path(argv[argv.index('--output-last-message')+1]).write_text('{"rules": []}')
            events=[{'type':'turn.started'},{'type':'turn.completed'}]
            if effective:events[-1]['effective_model']=effective
            return subprocess.CompletedProcess(argv,1 if failure else 0,'\n'.join(map(json.dumps,events)),'model does not exist secret-value' if failure else '')
        with patch('krugradeai.codex_provider.subprocess.run',side_effect=transport) as mocked:
            if failure or effective=='wrong':
                with self.assertRaises(Exception):provider.generate('private input secret-value')
            else:provider.generate('private input secret-value')
            self.assertEqual(mocked.call_count,1)
        text=log.read_text();self.assertNotIn('secret-value',text)
        return json.loads(text.splitlines()[-1])

    def test_unverified_success_provenance(self):
        event=self.probe()
        self.assertEqual(event['verification_status'],'UNVERIFIED')
        self.assertEqual(event['provider'],'codex_cli');self.assertTrue(event['timestamp'])
        self.assertEqual(event['resolved_configuration']['role'],'refiner')

    def test_verified_transport_identity(self):
        self.assertEqual(self.probe('gpt-6-astra')['verification_status'],'VERIFIED')

    def test_mismatch_rejected_without_substitution(self):
        self.assertEqual(self.probe('wrong')['verification_status'],'FAILED')

    def test_unavailable_failed_without_retry_or_secrets(self):
        event=self.probe(failure=True)
        self.assertEqual(event['verification_status'],'FAILED');self.assertEqual(event['failure_category'],'unsupported_model')

    def test_cli_show_training_models_no_dataset_access(self):
        from krugradeai.__main__ import main
        output=io.StringIO()
        with contextlib.redirect_stdout(output):code=main(['train','--config',str(self.config),'--grader-model','custom','--reflector-model','other','--show-model-config'])
        self.assertEqual(code,0);data=json.loads(output.getvalue())
        self.assertEqual(data['grader']['model'],'custom');self.assertEqual(data['reflector']['model'],'other')

    def test_cli_show_evaluation(self):
        from krugradeai.__main__ import main
        output=io.StringIO()
        with contextlib.redirect_stdout(output):code=main(['evaluate','--config',str(self.eval),'--model','custom-eval','--show-model-config'])
        self.assertEqual(code,0);self.assertEqual(json.loads(output.getvalue())['evaluation_grader']['model'],'custom-eval')

    def test_resume_override_rejected(self):
        from krugradeai.__main__ import main
        with contextlib.redirect_stdout(io.StringIO()):code=main(['train','--resume','unused','--model','new'])
        self.assertEqual(code,1)

    def test_environment_secrets_not_copied(self):
        c=load_training_config(self.config,env={'OPENAI_API_KEY':'secret-value','GRADER_MODEL':'custom'})
        self.assertNotIn('secret-value',c.model_dump_json())

    def test_legacy_alias(self):
        self.config.write_text('{"model":"legacy-grader"}')
        self.assertEqual(load_training_config(self.config,env={}).models.grader,'legacy-grader')

    def test_json_global_over_environment_role(self):
        self.config.write_text('{"timeout_seconds":90,"reasoning_effort":"high"}')
        c=load_training_config(self.config,env={'GRADER_TIMEOUT_SECONDS':'27','GRADER_REASONING_EFFORT':'low'})
        self.assertEqual(resolve_route(c,'grader').timeout_seconds,90)
        self.assertEqual(resolve_route(c,'grader').reasoning_effort,'high')

    def test_process_global_over_dotenv_role(self):
        (self.root/'.env').write_text('GRADER_TIMEOUT_SECONDS=27\nGRADER_REASONING_EFFORT=low\n')
        c=load_training_config(self.config,env={'LLM_TIMEOUT_SECONDS':'90','REASONING_EFFORT':'high'})
        self.assertEqual(resolve_route(c,'grader').timeout_seconds,90)
        self.assertEqual(resolve_route(c,'grader').reasoning_effort,'high')

    def test_role_wins_within_same_source(self):
        c=load_training_config(self.config,env={'LLM_TIMEOUT_SECONDS':'90','GRADER_TIMEOUT_SECONDS':'27'})
        self.assertEqual(resolve_route(c,'grader').timeout_seconds,27)

    def test_evaluation_summary_resolved_settings(self):
        from krugradeai.evaluation_runner import run
        from test_training_data import row
        r=row(1,'validation');p=self.root/'data.jsonl';p.write_text(json.dumps(r)+'\n')
        prompt=self.root/'prompt.txt';prompt.write_text('Grade')
        from krugradeai.evaluation_config import EvaluationConfig
        c=EvaluationConfig(dataset=str(p),split='validation',prompts=[dict(name='one',file=str(prompt))],provider='mock',
            output_directory=str(self.root/'runs'),role_settings={'evaluation_grader':{'timeout_seconds':27}})
        class Mock:
            def generate(self,request):return '{"human_review_required":true,"review_reason":"Review"}'
        result=run(c,provider_factory=lambda *args:Mock())
        self.assertEqual(result['model_settings']['timeout_seconds'],27)
        self.assertIn('reasoning_effort',result['model_settings'])
        self.assertEqual(result['variants'][0]['resolved_configuration']['timeout_seconds'],27)

    def test_cli_prompt_comparison_override_stays_constant(self):
        data=json.loads(self.eval.read_text())
        data.update(model='old',prompts=[dict(name='a',file='a.txt',model='old'),dict(name='b',file='b.txt',model='old')])
        self.eval.write_text(json.dumps(data))
        c=load_config(self.eval,env={},overrides={'models':{'evaluation_grader':'new'}})
        self.assertEqual(c.model,'new');self.assertEqual({p.model for p in c.prompts},{'new'})
