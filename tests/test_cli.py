"""Exercise the installed interface and real, optional archive inputs."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import cellgemma_robust as robust
from cellgemma_robust.cli import main

SAMPLE = Path(__file__).resolve().parents[1] / "examples/rhoxf2_set.npz"


def test_optional_imports_are_lazy():
    code = (
        "import sys; from cellgemma_robust import NumpyExpressionDecoder, CleanExpressionDecoder;"
        "assert {'torch', 'transformers', 'rdkit'}.isdisjoint(sys.modules)"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_public_exports_are_resolvable():
    for name in robust.__all__:
        assert getattr(robust, name) is not None
    with pytest.raises(AttributeError):
        _ = robust.missing_export


def test_version(capsys):
    with pytest.raises(SystemExit) as outcome:
        main(["--version"])
    assert outcome.value.code == 0
    assert capsys.readouterr().out.strip() == robust.__version__


def test_canonicalize(capsys):
    pytest.importorskip("rdkit")
    main(["canonicalize", "OCC"])
    assert capsys.readouterr().out.strip() == "CCO"


@pytest.mark.parametrize(
    "args",
    [
        ["canonicalize", "C("],
        ["inspect-decoder-bounds", "absent-directory"],
        ["replay-compare", str(SAMPLE)],
        ["replay-compare", "--archive", ".", "--decoder-dir", "."],
    ],
)
def test_cli_errors(args, capsys):
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 2
    assert "error:" in capsys.readouterr().err


def test_real_sample_and_bounds(capsys):
    if "CELLGEMMA_ARCHIVE" not in os.environ:
        pytest.skip("Set CELLGEMMA_ARCHIVE to load original decoder weights")
    archive = Path(os.environ["CELLGEMMA_ARCHIVE"])
    model = archive / "cellgemma-e4b"
    main(["inspect-decoder-bounds", str(model)])
    bounds = json.loads(capsys.readouterr().out)
    assert len(bounds) == 13
    main(["replay-compare", str(SAMPLE), "--decoder-dir", str(model / "decoders/norman")])
    output = json.loads(capsys.readouterr().out)
    assert output["bounds"] == [bounds["norman"]["up"], bounds["norman"]["down"]]
    expected = json.loads((archive / "phase2/results/phase2_replay.json").read_text())
    for k, key in zip(
        ("official", "first", "dedup", "clean"),
        ("vanilla", "first1", "dedup1", "clean1"),
        strict=True,
    ):
        assert output["mse_vs_truth"][k] == pytest.approx(
            expected["example"]["metrics"][key]["mse"], abs=1e-5, rel=0
        )
