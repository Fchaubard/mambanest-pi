"""Unit tests for MambaNest v2 GitHub Release URL resolution, session memory normalization, and iOS project structure."""
from __future__ import annotations

from pathlib import Path

from soma_bptt.chat import fetch as F
from pi_harness.runtime import session_memory as SM


def test_github_release_flat_url_mapping():
    src = F.Source("https://github.com/Fchaubard/mambanest-pi/releases/download/weights-v2")
    assert src.kind == "http"
    assert src.gh_release_base == "https://github.com/Fchaubard/mambanest-pi/releases/download/weights-v2"
    assert src.gh_prefix == ""

    req_man = src._request("pi-memgpt-4096/manifest_v5_8192_r2.json", 0)
    assert req_man.full_url == (
        "https://github.com/Fchaubard/mambanest-pi/releases/download/weights-v2/"
        "pi-memgpt-4096__manifest_v5_8192_r2.json"
    )

    req_exp = src._request("pi-memgpt-4096/body/pi81m-v2r11-liveweb-grounding_grpo_v3_int6.safetensors", 1024, 4095)
    assert req_exp.full_url == (
        "https://github.com/Fchaubard/mambanest-pi/releases/download/weights-v2/"
        "pi-memgpt-4096__body__pi81m-v2r11-liveweb-grounding_grpo_v3_int6.safetensors"
    )
    assert req_exp.get_header("Range") == "bytes=1024-4095"


def test_github_release_tshirt_prefixed_source():
    ts_src = F.Source("https://github.com/Fchaubard/mambanest-pi/releases/download/weights-v2/tshirt_seeds_grpo_v7")
    assert ts_src.gh_release_base == "https://github.com/Fchaubard/mambanest-pi/releases/download/weights-v2"
    assert ts_src.gh_prefix == "tshirt_seeds_grpo_v7"

    req = ts_src._request("800m/body_int6.safetensors", 0)
    assert req.full_url == (
        "https://github.com/Fchaubard/mambanest-pi/releases/download/weights-v2/"
        "tshirt_seeds_grpo_v7__800m__body_int6.safetensors"
    )


def test_session_memory_identity_and_caret_normalization():
    nm, is_pure = SM.extract_user_name_from_utterance("hi im francois!")
    assert nm == "Francois"
    assert is_pure is True
    assert "2 to the power of 10" in SM.normalize_casual_user_text("what is 2^10")


def test_ios_project_structure():
    repo = Path(__file__).resolve().parents[1]
    assert (repo / "ios" / "MambaNest.xcodeproj" / "project.pbxproj").is_file()
    assert (repo / "ios" / "MambaNestApp" / "Engine" / "MambaModelDownloader.swift").is_file()
    assert (repo / "ios" / "MambaNestApp" / "Engine" / "MambaMetalEngine.swift").is_file()
    assert (repo / "ios" / "scripts" / "fetch_ios_models.sh").is_file()
