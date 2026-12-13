import json
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from app.evaluation import deepeval_service
from app.evaluation.deepeval_service import (
    EvaluationConfigurationError,
    _create_judge,
    _load_deepeval_components,
    _read_evaluation_settings,
    evaluate_answer,
)


class _FakeTestCase:
    def __init__(self, **kwargs):
        self.fields = kwargs


class _FakeJudge:
    def get_model_name(self):
        return "mock-evaluation-judge"


class _FakeMetric:
    score_value = 0.8
    reason_value = "The answer meets the evaluation criteria."
    failure = None

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.score = None
        self.success = None
        self.reason = None

    async def a_measure(self, test_case, _show_indicator=True):
        self.test_case = test_case
        if self.failure:
            raise RuntimeError(self.failure)
        self.score = self.score_value
        self.success = self.score >= self.kwargs["threshold"]
        self.reason = self.reason_value

    def measure(self, *_args, **_kwargs):
        raise AssertionError("The async metric method should be used.")


class _FakeRelevancyMetric(_FakeMetric):
    instances = []
    score_value = 0.9
    failure = None

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.instances.append(self)


class _FakeQualityMetric(_FakeMetric):
    instances = []
    score_value = 0.6
    failure = None

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.instances.append(self)


def _fake_components():
    params = SimpleNamespace(
        INPUT="input",
        ACTUAL_OUTPUT="actual_output",
        EXPECTED_OUTPUT="expected_output",
    )
    return deepeval_service._DeepEvalComponents(
        answer_relevancy_metric=_FakeRelevancyMetric,
        geval_metric=_FakeQualityMetric,
        llm_test_case=_FakeTestCase,
        single_turn_params=params,
        openai_model=Mock(),
        gemini_model=Mock(),
        ollama_model=Mock(),
    )


class DeepEvalServiceTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        _FakeRelevancyMetric.instances = []
        _FakeRelevancyMetric.failure = None
        _FakeQualityMetric.instances = []
        _FakeQualityMetric.failure = None

    async def test_returns_individual_scores_reasons_and_threshold_status(self):
        with (
            patch.dict(
                os.environ,
                {
                    "AGENTFLOW_EVALUATION_PROVIDER": "ollama",
                    "AGENTFLOW_EVALUATION_MODEL": "local-judge",
                },
                clear=True,
            ),
            patch(
                "app.evaluation.deepeval_service._load_deepeval_components",
                return_value=_fake_components(),
            ),
            patch(
                "app.evaluation.deepeval_service._create_judge",
                return_value=_FakeJudge(),
            ),
        ):
            result = await evaluate_answer(
                input="What is the answer?",
                actual_output="The answer is 42.",
                expected_output="42.",
            )

        self.assertEqual(result.status, "completed")
        self.assertFalse(result.passed)
        self.assertEqual(result.judge_model, "mock-evaluation-judge")
        self.assertGreaterEqual(result.evaluation_latency_ms, 0)
        self.assertEqual(result.answer_relevancy.score, 0.9)
        self.assertTrue(result.answer_relevancy.passed)
        self.assertEqual(
            result.answer_relevancy.reason,
            "The answer meets the evaluation criteria.",
        )
        self.assertEqual(result.answer_quality.score, 0.6)
        self.assertFalse(result.answer_quality.passed)
        self.assertEqual(
            _FakeRelevancyMetric.instances[0].kwargs["threshold"],
            0.7,
        )
        self.assertEqual(_FakeQualityMetric.instances[0].kwargs["threshold"], 0.7)
        self.assertEqual(
            _FakeQualityMetric.instances[0].kwargs["evaluation_params"],
            ["input", "actual_output", "expected_output"],
        )
        self.assertTrue(
            _FakeQualityMetric.instances[0].kwargs["include_reason"]
        )
        test_case = _FakeRelevancyMetric.instances[0].test_case
        self.assertEqual(
            test_case.fields,
            {
                "input": "What is the answer?",
                "actual_output": "The answer is 42.",
                "expected_output": "42.",
            },
        )

    async def test_metric_failure_returns_null_score_without_error_text(self):
        _FakeRelevancyMetric.failure = "sensitive provider details"
        with (
            patch.dict(
                os.environ,
                {
                    "AGENTFLOW_EVALUATION_PROVIDER": "ollama",
                    "AGENTFLOW_EVALUATION_MODEL": "local-judge",
                },
                clear=True,
            ),
            patch(
                "app.evaluation.deepeval_service._load_deepeval_components",
                return_value=_fake_components(),
            ),
            patch(
                "app.evaluation.deepeval_service._create_judge",
                return_value=_FakeJudge(),
            ),
        ):
            result = await evaluate_answer(
                input="Question",
                actual_output="Answer",
                expected_output="Expected",
            )

        self.assertEqual(result.status, "partial")
        self.assertIsNone(result.passed)
        self.assertIsNone(result.answer_relevancy.score)
        self.assertIsNone(result.answer_relevancy.passed)
        self.assertIsNone(result.answer_relevancy.reason)
        self.assertEqual(
            result.answer_relevancy.error,
            "Evaluation failed (RuntimeError).",
        )
        self.assertNotIn(
            "sensitive provider details",
            result.answer_relevancy.error,
        )
        self.assertEqual(result.answer_quality.score, 0.6)

    def test_rejects_unsupported_provider_and_missing_credentials(self):
        with (
            patch.dict(
                os.environ,
                {"AGENTFLOW_EVALUATION_PROVIDER": "unsupported"},
                clear=True,
            ),
            self.assertRaises(EvaluationConfigurationError),
        ):
            _read_evaluation_settings()

        with (
            patch.dict(
                os.environ,
                {
                    "AGENTFLOW_EVALUATION_PROVIDER": "openai",
                    "AGENTFLOW_EVALUATION_MODEL": "mock-model",
                    "OPENAI_API_KEY": "",
                },
                clear=True,
            ),
            self.assertRaisesRegex(
                EvaluationConfigurationError,
                "OPENAI_API_KEY",
            ),
        ):
            _read_evaluation_settings()

    def test_creates_openai_and_gemini_judges_with_provider_credentials(self):
        components = _fake_components()
        provider_settings = (
            (
                "openai",
                "OPENAI_API_KEY",
                "openai-secret",
                components.openai_model,
            ),
            (
                "gemini",
                "GOOGLE_API_KEY",
                "gemini-secret",
                components.gemini_model,
            ),
        )
        for provider, key_name, api_key, model_factory in provider_settings:
            with self.subTest(provider=provider):
                with patch.dict(
                    os.environ,
                    {
                        "AGENTFLOW_EVALUATION_PROVIDER": provider,
                        "AGENTFLOW_EVALUATION_MODEL": "mock-model",
                        key_name: api_key,
                    },
                    clear=True,
                ):
                    settings = _read_evaluation_settings()
                _create_judge(settings, components)

                model_factory.assert_called_once_with(
                    model="mock-model",
                    api_key=api_key,
                )

    def test_builds_compatible_local_ollama_judge(self):
        with patch.dict(
            os.environ,
            {
                "AGENTFLOW_EVALUATION_PROVIDER": "ollama",
                "AGENTFLOW_EVALUATION_MODEL": "local-judge",
                "OLLAMA_BASE_URL": "http://localhost:11434",
            },
            clear=True,
        ):
            settings = _read_evaluation_settings()
            judge = _create_judge(
                settings,
                _load_deepeval_components(),
            )

        self.assertEqual(judge.get_model_name(), "local-judge (Ollama)")
        self.assertTrue(callable(judge.a_generate))

    def test_installed_deepeval_exposes_supported_parameter_enum(self):
        components = _load_deepeval_components()
        self.assertEqual(
            components.single_turn_params.ACTUAL_OUTPUT.value,
            "actual_output",
        )
        self.assertEqual(
            components.single_turn_params.EXPECTED_OUTPUT.value,
            "expected_output",
        )


class EvaluationDatasetTests(unittest.TestCase):
    def test_dataset_covers_all_specialized_agents(self):
        dataset_path = (
            Path(__file__).parents[1]
            / "app"
            / "evaluation"
            / "dataset.json"
        )
        cases = json.loads(dataset_path.read_text(encoding="utf-8"))
        self.assertEqual(
            {case["agent"] for case in cases},
            {"technical", "analysis", "support", "general"},
        )
        self.assertTrue(
            all(
                case.get("input") and case.get("expected_output")
                for case in cases
            )
        )


if __name__ == "__main__":
    unittest.main()
