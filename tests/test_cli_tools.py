# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""Tests for the ``docling-tools`` CLI.

These exercise the option surface of ``docling-tools models`` without
downloading anything: the downloader entry points are replaced with recorders
so the tests can assert which model selection the CLI derives from a given set
of flags. That mapping is the actual contract of these commands -- everything
else they do is delegated.
"""

import json
import re
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

import docling.cli.models as models_cli
from docling.cli.models import _AvailableModels, _default_models
from docling.cli.tools import app
from docling.datamodel.asr_model_specs import _DISTIL_WHISPER_OPENAI_CHECKPOINTS

# Under CI Rich thinks it has a terminal and styles the error panel, landing
# escapes between the border and the wrapped halves of a sentence.
# `TERM=dumb` turns that off, so the panel arrives as plain wrapped text.
runner = CliRunner(env={"TERM": "dumb"})


@pytest.fixture
def recorded_download(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Replace ``download_models`` with a recorder returning its output dir."""
    recorded: dict[str, Any] = {}

    def _fake_download_models(**kwargs: Any) -> Path:
        recorded.update(kwargs)
        return kwargs["output_dir"]

    monkeypatch.setattr(models_cli, "download_models", _fake_download_models)
    return recorded


@pytest.fixture
def recorded_hf_download(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Replace ``download_hf_model`` with a recorder of per-repo calls."""
    calls: list[dict[str, Any]] = []

    def _fake_download_hf_model(**kwargs: Any) -> Path:
        calls.append(kwargs)
        return kwargs["local_dir"]

    monkeypatch.setattr(models_cli, "download_hf_model", _fake_download_hf_model)
    return calls


def _enabled(recorded: dict[str, Any]) -> set[str]:
    """The ``with_*`` selection flags the CLI turned on."""
    return {key for key, value in recorded.items() if key.startswith("with_") and value}


_BOX_DRAWING = re.compile(r"[\u2500-\u257f]")


def _flat(output: str) -> str:
    """Reduce a Rich error panel to a single line of plain text.

    Typer renders ``BadParameter`` messages inside a bordered panel and hard
    wraps them, so error text cannot be matched against the raw output.
    """
    return re.sub(r"\s+", " ", _BOX_DRAWING.sub(" ", output))


def test_tools_help_lists_models_subcommand():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "models" in result.output


@pytest.mark.parametrize(
    "args", [["-h"], ["models", "-h"], ["models", "download", "-h"]]
)
def test_tools_short_help(args: list[str]) -> None:
    result = runner.invoke(app, args)

    assert result.exit_code == 0
    assert "Usage" in result.output


def test_tools_without_arguments_shows_help():
    result = runner.invoke(app, [])
    # no_args_is_help=True makes Typer exit with the usage screen.
    assert result.exit_code != 0
    assert "Usage" in result.output


def test_models_without_arguments_shows_help():
    result = runner.invoke(app, ["models"])
    assert result.exit_code != 0
    assert "download" in result.output


@pytest.mark.parametrize("size", ["500m", "2b"])
def test_granite_docling_v2_download_selects_checkpoint(size, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        "docling.utils.model_downloader.download_hf_model",
        lambda **kwargs: calls.append(kwargs),
    )
    result = runner.invoke(
        app,
        ["models", "download", f"granite_docling_v2_{size}", "-o", str(tmp_path)],
    )

    assert result.exit_code == 0, result.output
    assert len(calls) == 1
    assert calls[0]["repo_id"] == f"ibm-granite/granite-docling-v2-{size}"
    assert calls[0]["local_dir"] == tmp_path / f"ibm-granite--granite-docling-v2-{size}"


def test_download_defaults_to_the_predefined_model_set(tmp_path, recorded_download):
    result = runner.invoke(app, ["models", "download", "-o", str(tmp_path)])

    assert result.exit_code == 0
    assert recorded_download["output_dir"] == tmp_path
    assert recorded_download["force"] is False
    assert recorded_download["progress"] is True
    assert _enabled(recorded_download) == {
        "with_layout",
        "with_tableformer",
        "with_code_formula",
        "with_picture_classifier",
        "with_rapidocr",
        "with_form_field_classifier",
    }
    assert len(_default_models) == 6


def test_download_all_selects_every_available_model(tmp_path, recorded_download):
    result = runner.invoke(app, ["models", "download", "-o", str(tmp_path), "--all"])

    assert result.exit_code == 0
    selection = {k: v for k, v in recorded_download.items() if k.startswith("with_")}
    assert len(selection) == (
        len(_AvailableModels)
        - len(models_cli._WHISPER_MODELS)
        - len(models_cli._WHISPER_DISTIL_MODELS)
        - len(models_cli._WHISPER_S2T_MODELS)
    )
    assert all(selection.values()), (
        f"not selected by --all: {_enabled(recorded_download) ^ set(selection)}"
    )
    assert recorded_download["whisper_models"] == []
    assert recorded_download["whisper_distil_models"] == []
    assert recorded_download["whisper_s2t_models"] == []


def test_download_all_with_asr_includes_native_whisper(tmp_path, recorded_download):
    result = runner.invoke(
        app, ["models", "download", "-o", str(tmp_path), "--all", "--asr"]
    )

    assert result.exit_code == 0
    assert set(recorded_download["whisper_models"]) == set(
        models_cli._WHISPER_MODELS.values()
    )
    assert set(recorded_download["whisper_distil_models"]) == set(
        _DISTIL_WHISPER_OPENAI_CHECKPOINTS
    )
    assert recorded_download["whisper_s2t_models"] == []


def test_download_one_native_whisper_model(tmp_path, recorded_download):
    result = runner.invoke(
        app, ["models", "download", "-o", str(tmp_path), "whisper_tiny"]
    )

    assert result.exit_code == 0
    assert recorded_download["whisper_models"] == ["tiny"]
    assert _enabled(recorded_download) == set()


def test_download_one_distil_whisper_model(tmp_path, recorded_download):
    result = runner.invoke(
        app, ["models", "download", "-o", str(tmp_path), "whisper_distil_small_en"]
    )

    assert result.exit_code == 0
    assert recorded_download["whisper_distil_models"] == ["distil-small.en"]
    assert recorded_download["whisper_models"] == []
    assert _enabled(recorded_download) == set()


def test_download_one_whisper_s2t_model(tmp_path, recorded_download):
    result = runner.invoke(
        app, ["models", "download", "-o", str(tmp_path), "whisper_small_en_s2t"]
    )

    assert result.exit_code == 0
    assert recorded_download["whisper_s2t_models"] == ["small.en"]
    assert recorded_download["whisper_models"] == []
    assert recorded_download["whisper_distil_models"] == []
    assert _enabled(recorded_download) == set()


def test_download_asr_requires_all(tmp_path):
    result = runner.invoke(app, ["models", "download", "-o", str(tmp_path), "--asr"])

    assert result.exit_code != 0
    assert "--asr requires --all" in _flat(result.output)


def test_download_explicit_models_override_the_defaults(tmp_path, recorded_download):
    result = runner.invoke(
        app, ["models", "download", "-o", str(tmp_path), "layout", "smolvlm"]
    )

    assert result.exit_code == 0
    assert _enabled(recorded_download) == {"with_layout", "with_smolvlm"}


def test_download_rejects_all_together_with_explicit_models(tmp_path):
    result = runner.invoke(
        app, ["models", "download", "-o", str(tmp_path), "--all", "layout"]
    )

    assert result.exit_code != 0
    assert "Cannot simultaneously set" in _flat(result.output)


def test_download_rejects_unknown_model_name(tmp_path):
    result = runner.invoke(
        app, ["models", "download", "-o", str(tmp_path), "not-a-model"]
    )

    assert result.exit_code != 0


def test_download_forwards_force_flag(tmp_path, recorded_download):
    result = runner.invoke(
        app, ["models", "download", "-o", str(tmp_path), "--force", "layout"]
    )

    assert result.exit_code == 0
    assert recorded_download["force"] is True


def test_quiet_download_prints_only_the_output_directory(tmp_path, recorded_download):
    result = runner.invoke(
        app, ["models", "download", "-o", str(tmp_path), "-q", "layout"]
    )

    assert result.exit_code == 0
    assert recorded_download["progress"] is False
    assert result.output.strip() == str(tmp_path)


def test_verbose_download_prints_offline_usage_hint(tmp_path, recorded_download):
    result = runner.invoke(app, ["models", "download", "-o", str(tmp_path), "layout"])

    assert result.exit_code == 0
    # Rich wraps and colours this hint, so normalise before matching.
    output = _flat(result.output)
    assert "Models downloaded into" in output
    assert "--artifacts-path" in output


def test_easyocr_lang_is_forwarded_when_easyocr_is_selected(
    tmp_path, recorded_download
):
    result = runner.invoke(
        app,
        [
            "models",
            "download",
            "-o",
            str(tmp_path),
            "--easyocr-lang",
            "en",
            "--easyocr-lang",
            "de",
            "easyocr",
        ],
    )

    assert result.exit_code == 0
    assert recorded_download["easyocr_languages"] == ["en", "de"]


def test_easyocr_lang_requires_the_easyocr_model(tmp_path):
    result = runner.invoke(
        app,
        ["models", "download", "-o", str(tmp_path), "--easyocr-lang", "en", "layout"],
    )

    assert result.exit_code != 0
    assert "requires the 'easyocr' model" in _flat(result.output)


def test_easyocr_lang_rejects_an_unresolvable_language(tmp_path):
    result = runner.invoke(
        app,
        [
            "models",
            "download",
            "-o",
            str(tmp_path),
            "--easyocr-lang",
            "not-a-language",
            "easyocr",
        ],
    )

    assert result.exit_code != 0


def test_rapidocr_backend_lang_is_forwarded_when_rapidocr_is_selected(
    tmp_path, recorded_download
):
    result = runner.invoke(
        app,
        [
            "models",
            "download",
            "-o",
            str(tmp_path),
            "--rapidocr-backend-lang",
            "onnxruntime:el",
            "rapidocr",
        ],
    )

    assert result.exit_code == 0
    assert recorded_download["rapidocr_models"] == ["onnxruntime:el"]


def test_rapidocr_backend_lang_requires_the_rapidocr_model(tmp_path):
    result = runner.invoke(
        app,
        [
            "models",
            "download",
            "-o",
            str(tmp_path),
            "--rapidocr-backend-lang",
            "onnxruntime:el",
            "layout",
        ],
    )

    assert result.exit_code != 0
    assert "requires the 'rapidocr' model" in _flat(result.output)


def test_rapidocr_backend_lang_rejects_a_malformed_spec(tmp_path):
    result = runner.invoke(
        app,
        [
            "models",
            "download",
            "-o",
            str(tmp_path),
            "--rapidocr-backend-lang",
            "no-separator-here",
            "rapidocr",
        ],
    )

    assert result.exit_code != 0


@pytest.mark.parametrize("model_size", ["tiny", "medium"])
def test_rapidocr_model_size_is_forwarded_when_rapidocr_is_selected(
    tmp_path, recorded_download, model_size: str
):
    result = runner.invoke(
        app,
        [
            "models",
            "download",
            "-o",
            str(tmp_path),
            "--rapidocr-model-size",
            model_size,
            "rapidocr",
        ],
    )

    assert result.exit_code == 0
    assert recorded_download["rapidocr_model_size"] == model_size


def test_rapidocr_model_size_defaults_to_small_when_omitted(
    tmp_path, recorded_download
):
    result = runner.invoke(app, ["models", "download", "-o", str(tmp_path), "rapidocr"])

    assert result.exit_code == 0
    assert recorded_download["rapidocr_model_size"] == "small"


def test_rapidocr_model_size_requires_the_rapidocr_model(tmp_path):
    result = runner.invoke(
        app,
        [
            "models",
            "download",
            "-o",
            str(tmp_path),
            "--rapidocr-model-size",
            "tiny",
            "layout",
        ],
    )

    assert result.exit_code != 0
    assert "requires the 'rapidocr' model" in _flat(result.output)


def test_rapidocr_model_size_rejects_an_invalid_value(tmp_path):
    result = runner.invoke(
        app,
        [
            "models",
            "download",
            "-o",
            str(tmp_path),
            "--rapidocr-model-size",
            "large",
            "rapidocr",
        ],
    )

    assert result.exit_code != 0


def test_rapidocr_model_size_rejects_unsupported_combination(tmp_path):
    """The maintainer's reproduction case: tiny has no Japanese checkpoint."""
    result = runner.invoke(
        app,
        [
            "models",
            "download",
            "-o",
            str(tmp_path),
            "--rapidocr-backend-lang",
            "onnxruntime:japan",
            "--rapidocr-model-size",
            "tiny",
            "rapidocr",
        ],
    )

    assert result.exit_code != 0
    assert "japan" in _flat(result.output)
    assert "tiny" in _flat(result.output)


def test_rapidocr_model_size_validates_the_default_backend_lang_set(
    tmp_path, recorded_download
):
    """No --rapidocr-backend-lang given -> the default pairs are still checked."""
    result = runner.invoke(
        app,
        [
            "models",
            "download",
            "-o",
            str(tmp_path),
            "--rapidocr-model-size",
            "tiny",
            "rapidocr",
        ],
    )

    assert result.exit_code == 0


def test_rapidocr_backend_lang_repeats_while_model_size_stays_scalar(
    tmp_path, recorded_download
):
    result = runner.invoke(
        app,
        [
            "models",
            "download",
            "-o",
            str(tmp_path),
            "--rapidocr-backend-lang",
            "onnxruntime:en",
            "--rapidocr-backend-lang",
            "torch:ch",
            "--rapidocr-model-size",
            "tiny",
            "rapidocr",
        ],
    )

    assert result.exit_code == 0
    assert recorded_download["rapidocr_models"] == ["onnxruntime:en", "torch:ch"]
    assert recorded_download["rapidocr_model_size"] == "tiny"


def test_download_hf_repo_maps_repo_ids_to_local_directories(
    tmp_path, recorded_hf_download
):
    result = runner.invoke(
        app,
        [
            "models",
            "download-hf-repo",
            "-o",
            str(tmp_path),
            "docling-project/docling-models",
            "org/other",
        ],
    )

    assert result.exit_code == 0
    assert [call["repo_id"] for call in recorded_hf_download] == [
        "docling-project/docling-models",
        "org/other",
    ]
    # The repo id is flattened into a single directory name.
    assert [call["local_dir"] for call in recorded_hf_download] == [
        tmp_path / "docling-project--docling-models",
        tmp_path / "org--other",
    ]
    assert all(call["force"] is False for call in recorded_hf_download)
    assert all(call["progress"] is True for call in recorded_hf_download)


def test_quiet_download_hf_repo_prints_only_the_output_directory(
    tmp_path, recorded_hf_download
):
    result = runner.invoke(
        app,
        ["models", "download-hf-repo", "-o", str(tmp_path), "-q", "org/repo"],
    )

    assert result.exit_code == 0
    assert recorded_hf_download[0]["progress"] is False
    # --quiet documents that only the directory is printed; the per-repo
    # progress line must stay suppressed here as it is for `download`.
    assert result.output.strip() == str(tmp_path)


def test_download_hf_repo_requires_at_least_one_repo(tmp_path):
    result = runner.invoke(app, ["models", "download-hf-repo", "-o", str(tmp_path)])

    assert result.exit_code != 0


@pytest.mark.parametrize("flag", [[], ["--no-manifest"]])
def test_download_lists_the_recorded_models_in_models_cdx_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flag: list[str]
) -> None:
    from docling.models.utils.model_manifest import record_url_file

    model_file = tmp_path / "rec.onnx"
    model_file.write_bytes(b"onnx")

    def _fake_download_models(**kwargs: Any) -> Path:
        record_url_file("https://example.org/rec.onnx", model_file)
        return kwargs["output_dir"]

    monkeypatch.setattr(models_cli, "download_models", _fake_download_models)
    result = runner.invoke(
        app, ["models", "download", "rapidocr", "-o", str(tmp_path), "-q", *flag]
    )

    assert result.exit_code == 0, result.output
    manifest = tmp_path / "models.cdx.json"
    if flag:
        assert not manifest.exists()
    else:
        (component,) = json.loads(manifest.read_text())["components"]
        assert component["externalReferences"][0]["url"] == (
            "https://example.org/rec.onnx"
        )


def test_download_without_manifest_does_not_ask_the_hub(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """--no-manifest downloads as before: no commit lookup, so it works offline."""
    import huggingface_hub

    class OfflineApi:
        def model_info(self, *args: Any, **kwargs: Any) -> None:
            raise AssertionError("model_info called with --no-manifest")

    asked: list[dict] = []

    def fake_snapshot_download(**kwargs: Any) -> str:
        asked.append(kwargs)
        return str(kwargs["local_dir"])

    monkeypatch.setattr(huggingface_hub, "HfApi", OfflineApi)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    result = runner.invoke(
        app,
        [
            "models",
            "download",
            "picture_classifier",
            "-o",
            str(tmp_path),
            "-q",
            "--no-manifest",
        ],
    )

    assert result.exit_code == 0, result.output
    assert asked, "the model was not downloaded"
    assert not (tmp_path / "models.cdx.json").exists()
