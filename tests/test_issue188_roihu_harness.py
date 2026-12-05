import os
from pathlib import Path

import ep24_settings

ROOT = Path(__file__).resolve().parents[1]

def read(path):
    return (ROOT / path).read_text(encoding="utf-8")

def test_roihu_bootstrap_and_runbook_exist():
    assert "requirements-roihu-steps1-6.txt" in read("scripts/roihu/install_roihu.sh")
    runbook = read("docs/ROIHU_STEPS_1_6.md")
    assert "gpumedium" in runbook
    assert "36 hour" in runbook
    assert "finland" in runbook and "poland" in runbook and "portugal" in runbook

def test_all_first_six_jobs_use_current_roihu_contract():
    names = [
        "step_1_roihu_preprocess.sbatch",
        "step_2_roihu_frame.sbatch",
        "step_3_roihu_video.sbatch",
        "step_4_roihu_summary.sbatch",
        "step_5_roihu_postprocess.sbatch",
        "step_6_roihu_discourse_analysis.sbatch",
    ]
    for name in names:
        text = read("scripts/roihu/" + name)
        assert "#SBATCH --partition=gpumedium" in text
        assert "#SBATCH --gres=gpu:gh200:1" in text
        assert "#SBATCH --time=36:00:00" in text
        assert "roihu_job_common.sh" in text
        assert "SLURM_SUBMIT_DIR" in text
        assert "LACLAUGPT_MULTIMODAL_PUBLIC_ROOT" in text
        assert 'dirname "${BASH_SOURCE[0]}"' not in text
        assert "roihu_preflight" in text
        # Step 3 runs the vLLM test venv because it needs the vLLM stack for
        # whole-video analysis (commit e3a6183); every other step uses the
        # plain interpreter. Both are still one task invoking the orchestrator.
        if name == "step_3_roihu_video.sbatch":
            assert '--ntasks=1 "${LACLAUGPT_VLLM_TEST_VENV}/bin/python"' in text
        else:
            assert "srun --ntasks=1 python3" in text

def test_private_configuration_is_not_embedded_in_new_harness():
    for path in [
        "scripts/roihu/install_roihu.sh",
        "scripts/roihu/roihu_job_common.sh",
        "scripts/roihu/preflight_steps_1_6.py",
    ]:
        text = read(path)
        assert "mongodb://" not in text
        assert "redis://" not in text
        assert "password=" not in text.lower()

def test_private_env_root_override_drives_derived_paths(tmp_path, monkeypatch):
    env_file = tmp_path / "bootstrap.env"
    relocated = tmp_path / "relocated-private"
    env_file.write_text(
        f"LACLAUGPT_EP24_PRIVATE_ROOT={relocated}\n",
        encoding="utf-8",
    )
    touched = (
        "LACLAUGPT_EP24_PRIVATE_ROOT",
        "LACLAUGPT_MULTIMODAL_PRIVATE_ROOT",
        "LACLAUGPT_EP24_INPUT_ROOT",
        "LACLAUGPT_EP24_OUTPUT_ROOT",
        "LACLAUGPT_MONGO_ENABLED",
        "LACLAUGPT_DATASET",
    )
    previous = {key: os.environ.get(key) for key in touched}
    for key in touched:
        monkeypatch.delenv(key, raising=False)

    try:
        ep24_settings.load_private_env(env_file)

        assert os.environ["LACLAUGPT_EP24_PRIVATE_ROOT"] == str(relocated)
        assert os.environ["LACLAUGPT_MULTIMODAL_PRIVATE_ROOT"] == str(relocated)
        assert os.environ["LACLAUGPT_EP24_INPUT_ROOT"] == str(relocated / "data" / "to_reprocess")
        assert os.environ["LACLAUGPT_EP24_OUTPUT_ROOT"] == str(relocated / "outputs")
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def test_roihu_common_exports_legacy_diagnostic_root_aliases():
    text = read("scripts/roihu/roihu_job_common.sh")
    assert 'export PUBLIC_ROOT=' in text
    assert 'export PRIVATE_ROOT=' in text
