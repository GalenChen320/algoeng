import asyncio
import json
import subprocess
import tempfile
import threading
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import analyze
import evaluate
from algoeng_harness.environment import PinnedDockerEnvironment


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def test_config_is_verifier_only_and_image_pinned(self):
        manifest = {"image_id": "sha256:" + "a" * 64}
        cfg = evaluate.trial_config(
            manifest, self.root / "task", self.root / "out", "test__123", "0-1", 7
        )
        self.assertEqual(cfg.agent.name, "nop")
        self.assertFalse(cfg.verifier.disable)
        self.assertEqual(cfg.verifier.env, {"ALGOENG_ROUNDS": "7"})
        self.assertEqual(cfg.environment.kwargs["image_id"], manifest["image_id"])
        self.assertFalse(cfg.environment.kwargs["freeze_submission"])
        self.assertEqual(cfg.source_trial.action, "regrade")
        self.assertFalse(cfg.agent.env)

    def test_corrupt_source_metadata_cannot_invalidate_a_score(self):
        source = self.root / "source/submission"
        source.mkdir(parents=True)
        (source.parent / "result.json").write_text("{")
        output = self.root / "evaluations"
        output.mkdir()
        manifest = {
            "submission_id": "id",
            "task_name": "algoeng/test",
            "task_short_name": "test",
            "source_trial": str(source.parent),
            "image_id": "sha256:" + "a" * 64,
        }

        def make_trial(config, **kwargs):
            (config.trials_dir / config.trial_name).mkdir()
            (config.trials_dir / config.trial_name / "cleanup-verifier.json").write_text(
                '{"state":"stopped"}'
            )
            return SimpleNamespace(
                run=AsyncMock(
                    return_value=SimpleNamespace(
                        verifier_result=SimpleNamespace(rewards={"reward": 2.0, "correct": 1.0}),
                        exception_info=None,
                    )
                )
            )

        with (
            patch.object(evaluate, "validate_submission", return_value=manifest),
            patch.object(evaluate, "materialize_submission"),
            patch.object(evaluate, "image_exists", return_value=True),
            patch.object(
                evaluate,
                "Task",
                side_effect=lambda p: SimpleNamespace(task_dir=p, name="algoeng/test"),
            ),
            patch.object(evaluate, "FrozenEvaluationTrial", side_effect=make_trial),
        ):
            row = asyncio.run(evaluate.evaluate_one(source, output, 0, "0-1", 1))
        self.assertEqual(row["state"], "completed")
        self.assertEqual(row["reward"], 2.0)
        self.assertIn("source_metadata_warning", row)

    def test_swallowed_cleanup_failure_is_not_reported_as_success(self):
        source = self.root / "source/submission"
        source.mkdir(parents=True)
        output = self.root / "output"
        output.mkdir()
        manifest = {
            "submission_id": "id",
            "task_name": "algoeng/test",
            "task_short_name": "test",
            "source_trial": str(source.parent),
            "image_id": "sha256:" + "a" * 64,
        }

        def make_trial(config, **kwargs):
            directory = config.trials_dir / config.trial_name
            directory.mkdir()
            (directory / "cleanup-verifier.json").write_text(
                '{"state":"failed","error":"still running"}'
            )
            return SimpleNamespace(
                run=AsyncMock(
                    return_value=SimpleNamespace(
                        verifier_result=SimpleNamespace(rewards={"reward": 2.0, "correct": 1.0}),
                        exception_info=None,
                    )
                )
            )

        with (
            patch.object(evaluate, "validate_submission", return_value=manifest),
            patch.object(evaluate, "materialize_submission"),
            patch.object(evaluate, "image_exists", return_value=True),
            patch.object(
                evaluate,
                "Task",
                side_effect=lambda p: SimpleNamespace(task_dir=p, name="algoeng/test"),
            ),
            patch.object(evaluate, "FrozenEvaluationTrial", side_effect=make_trial),
        ):
            row = asyncio.run(evaluate.evaluate_one(source, output, 0, "0-1", 1))
        self.assertEqual(row["state"], "infrastructure_failed")
        self.assertIsNone(row["reward"])
        self.assertEqual(row["observed_rewards"]["reward"], 2.0)
        self.assertEqual(row["cleanup_error"], "still running")

    def test_discover_batch_accounts_for_missing_submissions(self):
        for name in ("a__123", "b__456"):
            p = self.root / name
            p.mkdir()
            (p / "config.json").write_text("{}")
        (self.root / "result.json").write_text(json.dumps({"n_total_trials": 2}))
        self.assertEqual(len(evaluate.discover(self.root)), 2)
        (self.root / "result.json").write_text(json.dumps({"n_total_trials": 3}))
        with self.assertRaisesRegex(ValueError, "incomplete"):
            evaluate.discover(self.root)

    def test_existing_output_and_source_overlap_rejected(self):
        source = self.root / "source__123"
        source.mkdir()
        (source / "config.json").write_text("{}")
        self.assertEqual(evaluate.main([str(source), "--output", str(source / "evaluations")]), 2)
        out = self.root / "output"
        out.mkdir()
        sentinel = out / "keep"
        sentinel.write_text("unchanged")
        with (
            patch.object(evaluate.subprocess, "run", return_value=SimpleNamespace(returncode=0)),
            patch.object(evaluate, "allocatable_cores", return_value=[(2, 3)]),
            patch.object(evaluate.os, "sched_setaffinity"),
            patch.object(evaluate, "evaluate_batch") as batch,
        ):
            self.assertEqual(evaluate.main([str(source), "--output", str(out)]), 2)
            batch.assert_not_called()
        self.assertEqual(sentinel.read_text(), "unchanged")

    def test_frozen_pending_is_not_zero_or_missing_verifier(self):
        trial = self.root / "task__123"
        trial.mkdir()
        (trial / "result.json").write_text(
            json.dumps(
                {
                    "config": {"verifier": {"disable": True}},
                    "verifier": None,
                    "exception_info": None,
                }
            )
        )
        (trial / "submission-status.json").write_text(json.dumps({"state": "ready"}))
        row = analyze.load_trial(trial, self.root / "tasks")
        self.assertEqual(row["evaluation_state"], "pending")
        self.assertIsNone(row["reward"])
        self.assertIsNone(row["error"])

    def test_environment_freeze_occurs_after_stop_and_releases_lease(self):
        env = object.__new__(PinnedDockerEnvironment)
        env.session_id = "test__agent"
        env._freeze_submission = True
        env._submission_attempted = False
        env._submission_started = True
        env._submission_capture = {"image_id": "sha256:" + "a" * 64}
        env._trial_dir = self.root
        env._task_dir = self.root / "task"
        env._lease_dir = str(self.root / "lease")
        env._release = Mock()
        order = []

        async def stop(*args):
            order.append("stop")

        def freeze(*args):
            order.append("freeze")
            raise ValueError("collection missing")

        with (
            patch("harbor.environments.docker.docker.DockerEnvironment.stop", new=stop),
            patch("algoeng_harness.environment.subprocess.check_output", return_value=""),
            patch("algoeng_harness.submission.freeze_submission", side_effect=freeze),
            patch("algoeng_harness.environment.memory.release") as release,
        ):
            with self.assertRaisesRegex(ValueError, "collection missing"):
                asyncio.run(env.stop(True))
            release.assert_called_once()
        env._release.assert_called_once()
        self.assertEqual(order, ["stop", "freeze"])
        self.assertEqual(
            json.loads((self.root / "submission-status.json").read_text())["state"], "failed"
        )

    def test_artifact_upload_uses_supported_api_and_preserves_links(self):
        import tarfile

        from harbor.environments.base import BaseEnvironment

        workspace = self.root / "frozen/artifacts/workspace"
        workspace.mkdir(parents=True)
        (workspace / "build").write_text("test")
        (workspace / "build").chmod(0o755)
        (workspace / "absolute").symlink_to("/app/build")
        output = self.root / "evaluation/artifacts"
        output.mkdir(parents=True)
        env = Mock(spec=BaseEnvironment)
        env.upload_file = AsyncMock()
        env.empty_dirs = AsyncMock(return_value=SimpleNamespace(return_code=0))
        env.service_exec = AsyncMock(return_value=SimpleNamespace(return_code=0))
        seen = []

        async def upload(source_path, target_path):
            with tarfile.open(source_path) as tar:
                seen.extend(tar.getmembers())

        env.upload_file.side_effect = upload
        uploader = evaluate.FrozenArtifactUploader(
            self.root / "frozen",
            [{"source": "/app", "destination": "artifacts/workspace", "status": "ok"}],
        )
        asyncio.run(uploader.upload_artifacts(env, output))
        self.assertEqual(next(x for x in seen if x.name == "./absolute").linkname, "/app/build")
        self.assertEqual(next(x for x in seen if x.name == "./build").mode, 0o755)
        env.empty_dirs.assert_awaited_once_with(["/app"], chmod=True)
        env.upload_file.assert_awaited_once()

    def test_failed_clear_does_not_extract_and_empty_logs_need_no_local_directory(self):
        from harbor.environments.base import BaseEnvironment

        workspace = self.root / "frozen/artifacts/workspace"
        workspace.mkdir(parents=True)
        output = self.root / "eval/artifacts"
        output.mkdir(parents=True)
        env = Mock(spec=BaseEnvironment)
        env.upload_file = AsyncMock()
        env.empty_dirs = AsyncMock(return_value=SimpleNamespace(return_code=1))
        env.service_exec = AsyncMock(return_value=SimpleNamespace(return_code=0))
        uploader = evaluate.FrozenArtifactUploader(
            self.root / "frozen",
            [{"source": "/app", "destination": "artifacts/workspace", "status": "ok"}],
        )
        with self.assertRaisesRegex(RuntimeError, "Cannot clear"):
            asyncio.run(uploader.upload_artifacts(env, output))
        self.assertFalse(
            any(call.args[0].startswith("tar ") for call in env.service_exec.call_args_list)
        )
        env.reset_mock()
        env.empty_dirs.return_value = SimpleNamespace(return_code=0)
        uploader.entries = [
            {
                "source": "/logs/artifacts",
                "destination": "artifacts/logs/artifacts",
                "status": "empty",
            }
        ]
        asyncio.run(uploader.upload_artifacts(env, output))
        env.empty_dirs.assert_awaited_once_with(["/logs/artifacts"], chmod=True)
        env.upload_file.assert_not_called()

    def test_cleanup_uses_sanitized_project_and_quarantines_failed_stop(self):
        from algoeng_harness.cpus import try_acquire
        from algoeng_harness.memory import try_reserve

        for phase in ("agent", "verifier"):
            env = object.__new__(PinnedDockerEnvironment)
            env.session_id = "foo.bar__id" + (
                "__verifier__trial" if phase == "verifier" else "__env"
            )
            env._trial_dir = self.root
            env._lease_dir = str(self.root / "leases")
            env._freeze_submission = False
            env._release = Mock()
            with (
                patch(
                    "harbor.environments.docker.docker.DockerEnvironment.stop",
                    new_callable=AsyncMock,
                ),
                patch(
                    "algoeng_harness.environment.subprocess.check_output",
                    return_value="a" * 64 + "\n",
                ) as query,
                patch(
                    "algoeng_harness.environment.subprocess.run",
                    return_value=SimpleNamespace(returncode=1),
                ) as kill,
                patch("algoeng_harness.environment.memory.release") as release,
            ):
                with self.assertRaisesRegex(RuntimeError, "shutdown unconfirmed"):
                    asyncio.run(env.stop(True))
                self.assertIn(
                    "label=com.docker.compose.project=" + env.session_id.lower().replace(".", "-"),
                    query.call_args.args[0],
                )
                self.assertEqual(kill.call_args.args[0], ["docker", "kill", "a" * 64])
                env._release.assert_not_called()
                release.assert_not_called()
            self.assertEqual(
                json.loads((self.root / f"cleanup-{phase}.json").read_text())["state"], "failed"
            )
        with self.assertRaisesRegex(RuntimeError, "quarantined"):
            try_acquire(env._lease_dir, [(2, 3)], "next")
        with self.assertRaisesRegex(RuntimeError, "quarantined"):
            try_reserve(env._lease_dir, "next", 100, 1000)

    def test_run_script_modes(self):
        shell = Path(__file__).resolve().parents[1] / "run.sh"
        fake_python = self.root / "python"
        fake_python.write_text(
            '#!/bin/sh\ncase "$*" in *"cpus slots"*) echo 15;; *"print(int"*) echo 6900;; esac\n'
        )
        fake_python.chmod(0o755)
        harbor = self.root / "harbor"
        harbor.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
        harbor.chmod(0o755)
        taskset = self.root / "taskset"
        taskset.write_text('#!/bin/sh\nshift 2\nexec "$@"\n')
        taskset.chmod(0o755)
        import os

        for mode in (None, "immediate", "deferred"):
            env = {
                **os.environ,
                "HARBOR": str(harbor),
                "PATH": str(self.root) + ":" + os.environ["PATH"],
                "ALGOENG_JOBS_DIR": str(self.root / "jobs"),
                "ALGOENG_MEM_ESTIMATES": "",
            }
            env.pop("ALGOENG_EVALUATION_MODE", None)
            if mode:
                env["ALGOENG_EVALUATION_MODE"] = mode
            result = subprocess.run(
                ["bash", str(shell), "-a", "nop", "--job-name", "test"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("freeze_submission=true", result.stdout)
            self.assertEqual("--disable-verification" in result.stdout, mode == "deferred")
            for flag in ("--enable-verification", "--disable-verification"):
                rejected = subprocess.run(
                    ["bash", str(shell), "-a", "nop", "--job-name", "test", flag],
                    env=env,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(rejected.returncode, 2)
                self.assertIn("ALGOENG_EVALUATION_MODE", rejected.stderr)

    def test_multiple_jobs_include_all_agent_outcomes(self):
        jobs = [self.root / "a", self.root / "b"]
        for index, job in enumerate(jobs):
            trial = job / f"task__{index}"
            (trial / "submission").mkdir(parents=True)
            (trial / "result.json").write_text(
                json.dumps({"exception_info": {"exception_type": "AgentSafetyRefusalError"}})
            )
            (job / "result.json").write_text(json.dumps({"n_total_trials": 1}))
        self.assertEqual(
            evaluate.discover_sources(jobs),
            [jobs[0] / "task__0/submission", jobs[1] / "task__1/submission"],
        )

    def test_repeated_or_aliased_sources_are_rejected(self):
        trial = self.root / "task__x"
        (trial / "submission").mkdir(parents=True)
        alias = self.root / "alias"
        alias.symlink_to(trial, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            evaluate.discover_sources([trial, alias])

    def test_expected_count_fails_before_execution(self):
        trial = self.root / "task__x"
        (trial / "submission").mkdir(parents=True)
        with patch.object(evaluate, "run_cli_batch") as execute:
            self.assertEqual(
                evaluate.main(
                    [str(trial), "--output", str(self.root / "out"), "--expected-trials", "612"]
                ),
                2,
            )
        execute.assert_not_called()

    def test_output_overlap_with_second_source_rejected(self):
        a, b = self.root / "task__a", self.root / "task__b"
        for trial in (a, b):
            (trial / "submission").mkdir(parents=True)
        with patch.object(evaluate, "run_cli_batch") as execute:
            self.assertEqual(evaluate.main([str(a), str(b), "--output", str(b / "output")]), 2)
        execute.assert_not_called()


class AdmissionTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(
            patch.object(evaluate, "allocatable_cores", return_value=[(2, 3), (4, 5)])
        )
        self.stack.enter_context(
            patch("algoeng_harness.environment.allocatable_cores", return_value=[(2, 3), (4, 5)])
        )
        self.stack.enter_context(
            patch.object(evaluate.memory, "host_available_mb", return_value=100000)
        )
        self.docker = self.stack.enter_context(
            patch.object(
                evaluate.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "", "")
            )
        )

    def environment(self, owner, mb=8, budget=12):
        env = object.__new__(PinnedDockerEnvironment)
        env.session_id = owner
        env._lease_dir = str(self.root / "leases")
        env._lease = None
        env._host_cpus = "0-1"
        env._mem_budget_mb = budget
        env._mem_reserved_mb = 0
        env._memory_reservation_mb = Mock(return_value=mb)
        env._freeze_submission = False
        env._image_id = "sha256:" + "a" * 64
        env._trial_dir = self.root
        env._record = Mock()
        env._verify_pinning = AsyncMock()
        env.logger = Mock()
        return env

    async def spin_until(self, predicate):
        for _ in range(200):
            if predicate():
                return
            await asyncio.sleep(0.005)
        self.fail("Condition did not become true")

    def ledger(self):
        path = self.root / "leases/memory.json"
        return json.loads(path.read_text()) if path.exists() else {}

    async def test_fifo_prevents_small_job_bypassing_waiting_large_job(self):
        admission = evaluate.EvaluationAdmission(poll_sec=0.005)
        first, large, small = [
            self.environment(name, mb) for name, mb in (("first", 8), ("large", 10), ("small", 2))
        ]
        await admission.acquire(first)
        large_task = asyncio.create_task(admission.acquire(large))
        await self.spin_until(admission.queue.locked)
        small_task = asyncio.create_task(admission.acquire(small))
        await asyncio.sleep(0.03)
        self.assertEqual(set(self.ledger()), {"first"})
        admission.release_unstarted(first)
        await asyncio.wait_for(large_task, 2)
        await asyncio.wait_for(small_task, 2)
        self.assertEqual(set(self.ledger()), {"large", "small"})
        self.assertNotEqual(large._lease.core, small._lease.core)
        admission.release_unstarted(large)
        admission.release_unstarted(small)
        self.assertEqual(self.ledger(), {})

    async def test_cancel_queue_head_allows_next_and_preserves_live_owner(self):
        admission = evaluate.EvaluationAdmission(poll_sec=0.005)
        first, large, small = [
            self.environment(name, mb) for name, mb in (("first", 8), ("large", 10), ("small", 2))
        ]
        await admission.acquire(first)
        large_task = asyncio.create_task(admission.acquire(large))
        await self.spin_until(admission.queue.locked)
        small_task = asyncio.create_task(admission.acquire(small))
        large_task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await large_task
        await asyncio.wait_for(small_task, 2)
        self.assertEqual(set(self.ledger()), {"first", "small"})
        admission.release_unstarted(first)
        admission.release_unstarted(small)

    async def test_cancel_inflight_thread_waits_and_rolls_back_late_reservation(self):
        admission = evaluate.EvaluationAdmission(poll_sec=0.005)
        env = self.environment("late")
        entered, finish = threading.Event(), threading.Event()
        original = admission.try_reserve

        def slow(environment):
            entered.set()
            if not finish.wait(2):
                raise RuntimeError("Test thread deadline")
            return original(environment)

        with patch.object(admission, "try_reserve", side_effect=slow):
            task = asyncio.create_task(admission.acquire(env))
            await self.spin_until(entered.is_set)
            task.cancel()
            await asyncio.sleep(0.01)
            task.cancel()
            self.assertFalse(task.done())
            finish.set()
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertIsNone(env._lease)
        self.assertEqual(self.ledger(), {})

    async def test_no_core_and_query_failure_never_leave_partial_memory(self):
        admission = evaluate.EvaluationAdmission()
        env = self.environment("blocked")
        from algoeng_harness.cpus import try_acquire

        one = try_acquire(env._lease_dir, [(2, 3)], "external-one")
        two = try_acquire(env._lease_dir, [(4, 5)], "external-two")
        try:
            self.assertFalse(admission.try_reserve(env))
            self.assertEqual(self.ledger(), {})
        finally:
            one.release()
            two.release()
        self.docker.side_effect = subprocess.CalledProcessError(1, ["docker"])
        with self.assertRaises(subprocess.CalledProcessError):
            await admission.acquire(env)
        self.assertEqual(self.ledger(), {})

    async def test_memory_and_core_are_owned_until_real_environment_cleanup(self):
        admission = evaluate.EvaluationAdmission()
        env = self.environment("test__verifier__trial")
        await admission.acquire(env)
        lease = env._lease
        from algoeng_harness.cpus import try_acquire

        self.assertIsNone(try_acquire(env._lease_dir, [lease.core], "competitor"))
        with (
            patch("algoeng_harness.environment.memory.reserve", new_callable=AsyncMock) as reserve,
            patch("algoeng_harness.environment.acquire", new_callable=AsyncMock) as acquire,
            patch(
                "harbor.environments.docker.docker.DockerEnvironment.start", new_callable=AsyncMock
            ),
            patch(
                "harbor.environments.docker.docker.DockerEnvironment.stop", new_callable=AsyncMock
            ),
            patch.object(env, "_confirm_stopped", new_callable=AsyncMock),
        ):
            await env.start(False)
            reserve.assert_not_awaited()
            acquire.assert_not_awaited()
            self.assertIs(env._lease, lease)
            self.assertEqual(set(self.ledger()), {env.session_id})
            await env.stop(True)
        self.assertFalse(lease.held)
        self.assertEqual(self.ledger(), {})

    async def test_unconfirmed_cleanup_keeps_reservations_and_quarantines_pool(self):
        admission = evaluate.EvaluationAdmission()
        env = self.environment("test__verifier__trial")
        await admission.acquire(env)
        lease = env._lease
        with (
            patch(
                "harbor.environments.docker.docker.DockerEnvironment.stop", new_callable=AsyncMock
            ),
            patch.object(env, "_confirm_stopped", side_effect=RuntimeError("still alive")),
        ):
            with self.assertRaisesRegex(RuntimeError, "still alive"):
                await env.stop(True)
        self.assertTrue(lease.held)
        self.assertIn(env.session_id, self.ledger())
        with self.assertRaisesRegex(RuntimeError, "quarantined"):
            await admission.acquire(self.environment("next", 1))
        lease.release()

    async def test_oversized_or_unpinned_workload_refuses_admission(self):
        admission = evaluate.EvaluationAdmission()
        with self.assertRaisesRegex(ValueError, "exceeds"):
            await admission.acquire(self.environment("too-large", 20))
        self.docker.side_effect = [
            subprocess.CompletedProcess([], 0, "abc\n", ""),
            subprocess.CompletedProcess([], 0, "\n", ""),
        ]
        with self.assertRaisesRegex(RuntimeError, "unpinned"):
            await admission.acquire(self.environment("unpinned"))
        self.assertEqual(self.ledger(), {})

    async def test_disappearing_container_snapshot_retries_without_reserving(self):
        self.docker.side_effect = [
            subprocess.CompletedProcess([], 0, "abc\n", ""),
            subprocess.CompletedProcess([], 1, "", "Error: No such object: abc\n"),
            subprocess.CompletedProcess([], 0, "", ""),
        ]
        env = self.environment("next")
        self.assertFalse(evaluate.EvaluationAdmission.try_reserve(env))
        self.assertEqual(self.ledger(), {})

    async def test_wait_is_outside_start_timeout_and_actual_start_still_times_out(self):
        env = self.environment("test__verifier__trial")
        trial = object.__new__(evaluate.FrozenEvaluationTrial)
        trial.config = SimpleNamespace(environment=Mock(delete=True))
        trial.task = SimpleNamespace(short_name="test")
        trial.paths = Mock()
        trial.logger = Mock()
        trial._id = "trial-id"
        trial._environment_build_timeout_sec = 0.02
        trial._separate_verifier_session_id = Mock(return_value=env.session_id)
        trial._verifier_env_mounts = Mock(return_value=[])
        trial._validate_separate_verifier_env_policies = Mock()
        trial.on_phase = Mock()
        admission = evaluate.EvaluationAdmission()
        trial.admission = admission
        acquire = admission.acquire

        async def delayed(environment):
            await asyncio.sleep(0.04)
            await acquire(environment)

        definition = SimpleNamespace(directory=self.root, bundled_tests=True, config=Mock())
        plan = SimpleNamespace(verifier_env_baseline=Mock(), verifier_phase=Mock())
        factory = patch.object(
            evaluate.EnvironmentFactory, "create_environment_from_config", return_value=env
        )

        async def slow_start(*args, **kwargs):
            await asyncio.sleep(1)

        with (
            factory as create,
            patch.object(admission, "acquire", side_effect=delayed),
            patch(
                "harbor.environments.docker.docker.DockerEnvironment.start", new_callable=AsyncMock
            ),
            patch(
                "harbor.environments.docker.docker.DockerEnvironment.stop", new_callable=AsyncMock
            ),
            patch.object(env, "_confirm_stopped", new_callable=AsyncMock),
        ):
            async with trial._separate_verifier_env(definition, key="trial", plan=plan):
                self.assertTrue(env._lease.held)
            self.assertEqual(self.ledger(), {})
            self.assertIs(create.call_args.kwargs["task_env_config"], definition.config)
            self.assertEqual(create.call_args.kwargs["session_id"], env.session_id)
            with patch(
                "harbor.environments.docker.docker.DockerEnvironment.start", side_effect=slow_start
            ):
                with self.assertRaises(evaluate.EnvironmentStartTimeoutError):
                    async with trial._separate_verifier_env(definition, key="trial", plan=plan):
                        self.fail("Startup should time out")
            self.assertEqual(self.ledger(), {})

    async def test_settle_does_not_release_cleanup_on_repeated_cancellation(self):
        entered, complete = asyncio.Event(), asyncio.Event()
        released = []

        async def cleanup():
            entered.set()
            await complete.wait()
            released.append(True)

        async def owner():
            await evaluate.settle(asyncio.create_task(cleanup()))

        task = asyncio.create_task(owner())
        await entered.wait()
        task.cancel()
        await asyncio.sleep(0)
        task.cancel()
        await asyncio.sleep(0)
        self.assertFalse(task.done())
        self.assertEqual(released, [])
        complete.set()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(released, [True])

    async def test_default_environment_still_uses_original_resource_path(self):
        env = self.environment("ordinary__env")
        env._acquire_timeout_sec = 6900
        env._lease = None
        lease = Mock(core=(2, 3), cpuset="2,3", held=True)
        with (
            patch("algoeng_harness.environment.memory.reserve", new_callable=AsyncMock) as reserve,
            patch(
                "algoeng_harness.environment.acquire", new_callable=AsyncMock, return_value=lease
            ) as acquire,
            patch(
                "harbor.environments.docker.docker.DockerEnvironment.start", new_callable=AsyncMock
            ),
        ):
            await env.start(False)
        reserve.assert_awaited_once()
        acquire.assert_awaited_once()
        self.assertEqual(reserve.call_args.kwargs["timeout_sec"], 6900)
        self.assertIs(env._lease, lease)

    async def test_changed_reservation_identity_refuses_docker_start(self):
        admission = evaluate.EvaluationAdmission()
        env = self.environment("mismatch__verifier__trial")
        await admission.acquire(env)
        env._memory_reservation_mb.return_value = 10
        try:
            with patch(
                "harbor.environments.docker.docker.DockerEnvironment.start", new_callable=AsyncMock
            ) as start:
                with self.assertRaisesRegex(RuntimeError, "Invalid evaluation"):
                    await env.start(False)
                start.assert_not_awaited()
        finally:
            admission.release_unstarted(env)
        self.assertEqual(self.ledger(), {})

    async def test_repeated_failed_acquisitions_have_no_queue_deadline(self):
        env = self.environment("patient")
        admission = evaluate.EvaluationAdmission(poll_sec=0.001)
        attempt = admission.try_reserve
        calls = []

        def delayed(environment):
            calls.append(True)
            return attempt(environment) if len(calls) == 5 else False

        with patch.object(admission, "try_reserve", side_effect=delayed):
            await asyncio.wait_for(admission.acquire(env), 2)
        self.assertEqual(len(calls), 5)
        self.assertTrue(env._lease.held)
        admission.release_unstarted(env)

    async def test_batch_shares_admission_reports_waiting_and_obeys_slots(self):
        active = peak = 0
        admissions = []

        async def fake(source, output, index, host_cpus, rounds, *, admission, on_update):
            nonlocal active, peak
            admissions.append(admission)
            active += 1
            peak = max(active, peak)
            row = {"submission": str(source), "state": "running", "phase": "waiting_resources"}
            on_update(row)
            snapshot = json.loads((output / "evaluation.json").read_text())
            self.assertTrue(any(r.get("phase") == "waiting_resources" for r in snapshot["results"]))
            await asyncio.sleep(0.01)
            active -= 1
            return {**row, "state": "completed"}

        with patch.object(evaluate, "evaluate_one", side_effect=fake):
            rc = await evaluate.evaluate_batch(
                [self.root / str(i) for i in range(5)], self.root, 2, "0-1", None
            )
        self.assertEqual(rc, 0)
        self.assertEqual(peak, 2)
        self.assertEqual(len({id(a) for a in admissions}), 1)

    async def test_batch_exception_waits_for_other_workers_cleanup(self):
        entered = asyncio.Event()
        cleaned = []

        async def fake(source, output, index, *args, **kwargs):
            if index == 1:
                await entered.wait()
                raise OSError("report failure")
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                await asyncio.sleep(0.02)
                cleaned.append(index)

        with patch.object(evaluate, "evaluate_one", side_effect=fake):
            with self.assertRaisesRegex(OSError, "report failure"):
                await evaluate.evaluate_batch(
                    [self.root / str(i) for i in range(2)], self.root, 2, "0-1", None
                )
            self.assertEqual(cleaned, [0])

    async def test_batch_cancellation_marks_semaphore_waiters(self):
        entered = asyncio.Event()

        async def fake(*args, **kwargs):
            entered.set()
            await asyncio.Event().wait()

        with patch.object(evaluate, "evaluate_one", side_effect=fake):
            task = asyncio.create_task(
                evaluate.evaluate_batch(
                    [self.root / str(i) for i in range(3)], self.root, 1, "0-1", None
                )
            )
            await entered.wait()
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
        report = json.loads((self.root / "evaluation.json").read_text())
        self.assertEqual({r["state"] for r in report["results"]}, {"cancelled"})
        self.assertTrue(report["finished_at"])

    async def test_612_entries_share_24_slots_and_failure_does_not_cancel_peers(self):
        active = peak = 0
        admissions = set()

        async def fake(source, output, index, host_cpus, rounds, *, admission, on_update):
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            admissions.add(id(admission))
            try:
                await asyncio.sleep(0.002)
                failed = index == 7
                return {
                    "submission": str(source),
                    "state": "infrastructure_failed" if failed else "completed",
                    "reward": None if failed else 0 if index == 8 else 1,
                }
            finally:
                active -= 1

        with patch.object(evaluate, "evaluate_one", side_effect=fake):
            rc = await evaluate.evaluate_batch(
                [self.root / str(i) for i in range(612)], self.root, 24, "0-1", None
            )
        rows = json.loads((self.root / "evaluation.json").read_text())["results"]
        self.assertEqual((peak, len(admissions), len(rows), rc), (24, 1, 612, 1))
        self.assertEqual(sum(r["state"] == "completed" for r in rows), 611)
        self.assertEqual(rows[8]["reward"], 0)
        self.assertEqual(len({r["submission"] for r in rows}), 612)

    async def test_real_single_item_exception_is_contained(self):
        paths = [self.root / str(i) / "submission" for i in range(3)]
        seen_roots = []

        def validate(path):
            if path == paths[0]:
                raise ValueError("corrupt payload")
            return {
                "submission_id": path.parent.name,
                "task_name": "algoeng/test",
                "task_short_name": "test",
                "source_trial": str(path.parent),
                "image_id": "sha256:" + "a" * 64,
            }

        def materialize(source, root):
            seen_roots.append(root)
            root.mkdir()
            (root / "unique").write_text(source.parent.name)

        def trial(config, *, frozen_root, manifest, **kwargs):
            self.assertEqual((frozen_root / "unique").read_text(), manifest["submission_id"])
            directory = config.trials_dir / config.trial_name
            directory.mkdir()
            (directory / "cleanup-verifier.json").write_text('{"state":"stopped"}')
            reward = 0 if manifest["submission_id"] == "1" else 2
            return SimpleNamespace(
                run=AsyncMock(
                    return_value=SimpleNamespace(
                        verifier_result=SimpleNamespace(
                            rewards={"reward": reward, "correct": int(reward > 0)}
                        ),
                        exception_info=None,
                    )
                )
            )

        with (
            patch.object(evaluate, "validate_submission", side_effect=validate),
            patch.object(evaluate, "image_exists", return_value=True),
            patch.object(evaluate, "materialize_submission", side_effect=materialize),
            patch.object(
                evaluate,
                "Task",
                side_effect=lambda p: SimpleNamespace(name="algoeng/test", task_dir=p),
            ),
            patch.object(evaluate, "FrozenEvaluationTrial", side_effect=trial),
        ):
            rc = await evaluate.evaluate_batch(paths, self.root, 2, "0-1", None)
        rows = json.loads((self.root / "evaluation.json").read_text())["results"]
        self.assertEqual(rc, 1)
        self.assertEqual(
            [r["state"] for r in rows], ["infrastructure_failed", "completed", "completed"]
        )
        self.assertEqual([r["reward"] for r in rows], [None, 0, 2])
        self.assertEqual(len(set(seen_roots)), 2)
        self.assertTrue(all(not p.exists() for p in seen_roots))


if __name__ == "__main__":
    unittest.main()
