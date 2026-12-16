"""Tüm deney CLI'larını geçici bir klasörde çalıştır ve arşivle karşılaştır."""
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent


def equivalent(actual, expected, trail=""):
    if isinstance(expected, dict):
        assert actual.keys() == expected.keys(), trail
        for k, v in expected.items():
            equivalent(actual[k], v, f"{trail}.{k}")
    elif isinstance(expected, list):
        assert len(actual) == len(expected), trail
        for i, (a, e) in enumerate(zip(actual, expected)):
            equivalent(a, e, f"{trail}[{i}]")
    elif isinstance(expected, float):
        assert math.isclose(actual, expected, rel_tol=1e-7, abs_tol=1e-8), (trail, actual, expected)
    else:
        assert actual == expected, (trail, actual, expected)


def command(path, *args, env):
    return subprocess.check_output([sys.executable, str(HERE / path), *map(str, args)], cwd=HERE, env=env)


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    with TemporaryDirectory() as tmp:
        t = Path(tmp)
        env = dict(os.environ, PYTHONUTF8="1", MPLCONFIGDIR=str(t / "mpl"), OMP_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        reg = json.loads(command("regresyon/experiment.py", env=env))
        equivalent(reg, load(HERE / "regresyon/sonuclar.json"), "regresyon")
        print("PASS: regresyon JSON ve ham tahminler", flush=True)
        command("siniflandirma/run_classification.py", "--check-only", env=env)
        command("siniflandirma/run_classification.py", "--out", t / "sinif", env=env)
        old = HERE / "siniflandirma/results"
        equivalent(load(t / "sinif/results.json"), load(old / "results.json"), "siniflandirma")
        assert (t / "sinif/predictions.csv").read_bytes() == (old / "predictions.csv").read_bytes()
        print("PASS: sınıflandırma kontrolleri, JSON ve test tahminleri", flush=True)
        command("kumeleme/experiment.py", "--output", t / "kume", env=env)
        old = HERE / "kumeleme/sonuclar"
        equivalent(load(t / "kume/sonuclar.json"), load(old / "sonuclar.json"), "kumeleme")
        assert (t / "kume/ornek_kumeleri.csv").read_bytes() == (old / "ornek_kumeleri.csv").read_bytes()
        print("PASS: kümeleme JSON ve tekil atamalar", flush=True)
        command("sinir_aglari/neural_experiments.py", "--output", t / "neural.json", env=env)
        equivalent(load(t / "neural.json"), load(HERE / "sinir_aglari/neural-results.json"), "sinir_aglari")
        print("PASS: ADALINE/MADALINE ve Digits sonuçları", flush=True)
        command("temeller/foundations.py", "--self-test", env=env)
        equivalent(json.loads(command("temeller/foundations.py", env=env)), load(HERE / "temeller/sonuclar.json"), "temeller")
        print("PASS: temel yöntem testleri ve sonuçlar", flush=True)


if __name__ == "__main__":
    main()
