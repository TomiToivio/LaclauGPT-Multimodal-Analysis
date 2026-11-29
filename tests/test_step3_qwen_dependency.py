"""Ensure native Step 3 video preprocessing dependency is installed and gated."""
from pathlib import Path


def test_step3_qwen_dependency_is_explicit():
    requirements = Path("requirements/roihu-step3-video.txt").read_text()
    assert "qwen-vl-utils" in requirements


def test_step3_preflight_checks_exact_video_processor_api():
    preflight = Path("scripts/roihu/validate_step_environment.py").read_text()
    assert '3: ("pandas", "vllm", "transformers", "qwen_vl_utils", "pymongo", "redis")' in preflight
    assert "from qwen_vl_utils import process_vision_info" in preflight
    assert "setup_step_3_video.sh" in preflight


def test_both_step3_launchers_use_validated_persistent_interpreter():
    legacy = Path("scripts/roihu/step_3_roihu_video.sbatch").read_text()
    runner = Path("scripts/roihu/step_runner.sbatch").read_text()
    assert 'roihu_step_venv 3' in legacy
    assert 'validate_step_environment.py" --step 3' in legacy
    assert 'srun --export=ALL,RCLONE_BIN="${RCLONE_BIN}" --ntasks=1 "${LACLAUGPT_VLLM_TEST_VENV}/bin/python"' in legacy
    assert 'srun "${SRUN_ARGS[@]}" "${VENV}/bin/python"' in runner
