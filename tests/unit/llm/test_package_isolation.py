"""Guards that extensions.llm imports nothing from Weidr beyond Weidr.utils, and no
Qt, so it works in the headless app and can be moved out of the repository.

Runs in a subprocess: once another test has imported these packages,
sys.modules already holds them and an in-process check proves nothing.
"""

import os
import subprocess
import sys
import textwrap

_PROBE = textwrap.dedent(
    """
    import sys

    BLOCKED = ("PySide6", "Weidr.compare", "Weidr.ui", "Weidr.files", "Weidr.image", "lib")

    class _Block:
        def find_spec(self, name, path=None, target=None):
            if any(name == b or name.startswith(b + ".") for b in BLOCKED):
                raise AssertionError("extensions.llm imported " + name)
            return None

    sys.meta_path.insert(0, _Block())

    import extensions.llm
    import extensions.llm.yes_no
    import extensions.llm.media

    print("LLM_ISOLATED_OK")
    """
)


def test_llm_package_imports_only_utils():
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
    src_dir = os.path.join(project_root, "src")
    env = os.environ.copy()
    env["PYTHONPATH"] = project_root + os.pathsep + src_dir + os.pathsep + env.get("PYTHONPATH", "")

    result = subprocess.run(
        [sys.executable, "-c", _PROBE],
        cwd=project_root,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    assert "LLM_ISOLATED_OK" in result.stdout
