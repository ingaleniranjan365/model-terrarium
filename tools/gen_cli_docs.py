"""Write docs/CLI.md from the commands' --help text, so the reference can't drift from the code.

    uv run python tools/gen_cli_docs.py
"""
import contextlib
import io
from pathlib import Path

from model_terrarium import cli

COMMANDS = [[], ["trace"], ["prove"], ["links"], ["links", "record"], ["links", "batch"], ["links", "top"],
            ["links", "component"], ["links", "run"], ["links", "view"]]


def help_text(args):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.suppress(SystemExit):
        cli.main([*args, "--help"])
    return buf.getvalue().rstrip()


out = ["# Command reference", "",
       "Generated from each command's `--help` by `tools/gen_cli_docs.py`; run it again after changing an option.", "",
       "`trace`, `prove`, `links record` and `links batch` take `--preset tiny` to run on a small random model with no "
       "download ([running locally](RUNNING.md)).", ""]
for args in COMMANDS:
    out += [f"## `model-terrarium {' '.join(args)}`".replace("model-terrarium `", "model-terrarium`") if args else "## `model-terrarium`", "",
            "```text", help_text(args), "```", ""]
Path(__file__).resolve().parents[1].joinpath("docs", "CLI.md").write_text("\n".join(out))
print("wrote docs/CLI.md")
