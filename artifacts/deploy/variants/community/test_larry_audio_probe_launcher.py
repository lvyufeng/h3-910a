"""Exercise the Larry audio launcher locally with a synthetic staged tree.

The fixture bootstraps only a stub shell executable. It never imports torch,
contacts a host, creates a real lease, sources CANN, or runs a device operation.
"""
from __future__ import annotations

from pathlib import Path
import subprocess
import tempfile
import unittest


LAUNCHER = Path(__file__).resolve().parents[4] / "runtime/run_larry_audio_projection_probe.sh"


@unittest.skipUnless(Path("/bin/bash").is_file() and Path("/usr/bin/timeout").is_file(), "needs Bash and GNU timeout")
class LarryAudioLauncherTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="larry-audio-launch-test-")
        self.addCleanup(temp.cleanup)
        self.stage = Path(temp.name).resolve()
        self.root = self.stage / "h3-larry-audio-probe-test1234"
        self.root.mkdir(mode=0o700)
        for name in ("home", "tmp", "cache", "cann", "log", "extensions"):
            (self.root / name).mkdir(mode=0o700)
        for name in ("larry_audio_projection_probe.py", "larry_audio_probe_contract.py", "execution-gate.json"):
            (self.root / name).touch(mode=0o600)
        self.runtime = self.stage / "h3-variants-437-copied-runtime"
        self.runtime.mkdir(mode=0o700)
        for name in ("site", "compiler"):
            (self.runtime / name).mkdir()
        self.venv = self.stage / "h3-variants-21-cpython-20261130/venv"
        bindir = self.venv / "bin"
        bindir.mkdir(parents=True)
        python = bindir / "python"
        python.write_text('''#!/bin/bash
printf 'argv=%s\\n' "$@"
for key in HOME TMPDIR XDG_CACHE_HOME ASCEND_CACHE_PATH ASCEND_WORK_PATH ASCEND_PROCESS_LOG_PATH \
           TORCH_EXTENSIONS_DIR PYTHONPATH PATH LD_LIBRARY_PATH ASCEND_RT_VISIBLE_DEVICES \
           HF_HUB_OFFLINE TRANSFORMERS_OFFLINE TORCH_DEVICE_BACKEND_AUTOLOAD TORCH_COMPILE_DISABLE \
           PYTHONNOUSERSITE PYTHONDONTWRITEBYTECODE; do
    printf '%s=%s\\n' "$key" "${!key}"
done
for key in PYTHONHOME LD_PRELOAD ASCEND_VISIBLE_DEVICES ASCEND_CUSTOM_OPP_PATH; do
    if [[ -v $key ]]; then printf 'unexpected=%s\\n' "$key"; fi
done
''')
        python.chmod(0o700)
        self.cann = self.stage / "synthetic-cann.sh"
        self.cann.write_text('''export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}/synthetic-cann/python"
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:+$LD_LIBRARY_PATH:}/synthetic-cann/lib"
export PATH="/synthetic-cann/bin:$PATH"
''')
        # Substitute only resource paths in the test copy. Exercise the exact
        # argument, host, handoff, environment and no-replay rules unchanged.
        launcher = LAUNCHER.read_text()
        self.fixture = self.stage / "launcher.sh"
        for old, new in (("stage=/home\n", f'stage="{self.stage}"\n'),
                         ("cann=/usr/local/Ascend/cann-9.2.0/set_env.sh\n", f'cann="{self.cann}"\n')):
            self.assertEqual(launcher.count(old), 1)
            launcher = launcher.replace(old, new)
        self.fixture.write_text(launcher)

    def run_fixture(self, *args, env=None):
        # Emulate host identity in this process only. The wrapper's trusted
        # PATH still selects real stat/realpath/timeout on the synthetic tree.
        shell = '''
            uname() { case $1 in -s) printf 'Linux\\n';; -m) printf 'aarch64\\n';; *) return 1;; esac; }
            hostname() { printf '%s\\n' "$TEST_HOST"; }
            launcher=$1
            shift
            source "$launcher"
        '''
        return subprocess.run(["/bin/bash", "--noprofile", "--norc", "-c", shell, "launcher-test", str(self.fixture), *args],
                              cwd=self.root, capture_output=True, text=True, timeout=10,
                              env={"PATH": "/usr/bin:/bin", "TEST_HOST": "ascend58"} | (env or {}))

    def assert_refuses(self, result, reason):
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertIn(reason, result.stderr)

    def test_help_and_refusal_on_wrong_host(self):
        self.assertEqual(self.run_fixture("--help", env={"TEST_HOST": "devbox"}).returncode, 0)
        self.assert_refuses(self.run_fixture(env={"TEST_HOST": "ascend88"}), "exact leased")
        self.assert_refuses(self.run_fixture("--diagnostic-only"), "fixed experiment")

    def test_never_replays_if_attempt_already_exists(self):
        # Even a dangling path is not evidence that a replay would be safe.
        (self.root / "attempt.json").symlink_to("nowhere")
        self.assert_refuses(self.run_fixture(), "reconcile instead of replaying")

    def test_refuses_inherited_worker_and_redirected_dependencies(self):
        self.assert_refuses(self.run_fixture(env={"WORLD_SIZE": "8"}), "outside an existing worker")
        (self.runtime / "site").rename(self.runtime / "redirected")
        (self.runtime / "site").symlink_to("redirected", target_is_directory=True)
        self.assert_refuses(self.run_fixture(), "missing canonical staged site")

    def test_refuses_absent_or_redirected_compiler_tree(self):
        compiler = self.runtime / "compiler"
        displaced = self.runtime / "displaced-compiler"
        # Both paths are inside this unittest's exact synthetic staged tree.
        self.assertEqual(compiler.resolve(), compiler)
        self.assertEqual(displaced.resolve(), displaced)
        compiler.rename(displaced)
        self.assert_refuses(self.run_fixture(), "missing canonical staged compiler")
        compiler.symlink_to(displaced.name, target_is_directory=True)
        self.assert_refuses(self.run_fixture(), "missing canonical staged compiler")

    def test_exact_cli_and_private_offline_environment(self):
        result = self.run_fixture(env={"PYTHONPATH": "/inherited/python", "PYTHONHOME": "/inherited/home",
                                       "LD_LIBRARY_PATH": "/inherited/lib", "ASCEND_VISIBLE_DEVICES": "6,7",
                                       "ASCEND_RT_VISIBLE_DEVICES": "6,7", "ASCEND_CUSTOM_OPP_PATH": "/inherited/opp"})
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = result.stdout.splitlines()
        self.assertEqual(lines[:4], ["argv=-s", "argv=-B", f"argv={self.root}/larry_audio_projection_probe.py", "argv=--diagnostic-only"])
        self.assertEqual(dict(line.split("=", 1) for line in lines[4:]), {
            "HOME": str(self.root / "home"), "TMPDIR": str(self.root / "tmp"),
            "XDG_CACHE_HOME": str(self.root / "cache"), "ASCEND_CACHE_PATH": str(self.root / "cann"),
            "ASCEND_WORK_PATH": str(self.root / "cann"), "ASCEND_PROCESS_LOG_PATH": str(self.root / "log"),
            "TORCH_EXTENSIONS_DIR": str(self.root / "extensions"),
            "PYTHONPATH": f"{self.runtime}/site:{self.runtime}/compiler:/synthetic-cann/python",
            "PATH": f"{self.venv}/bin:/synthetic-cann/bin:/usr/bin:/bin", "LD_LIBRARY_PATH": "/synthetic-cann/lib",
            "ASCEND_RT_VISIBLE_DEVICES": "0", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
            "TORCH_DEVICE_BACKEND_AUTOLOAD": "0", "TORCH_COMPILE_DISABLE": "1", "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        })


if __name__ == "__main__":
    unittest.main()
