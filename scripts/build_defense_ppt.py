"""Rebuild the merged deck from the teammate's original 14-slide presentation.

Requires Node.js with @oai/artifact-tool (tested with 2.8.194). The editable
deck and its PDF are checked in, so presenting does not require this pipeline.
"""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_REV = "59cb8a4b6785721a6582320d912dd439897936ca"
DECK = Path("reports/defense/SET4750G_final_defense.pptx")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Original 14-slide PPTX (default: read Git history)")
    parser.add_argument("--output", type=Path, default=ROOT / DECK.with_suffix(".rebuilt.pptx"))
    parser.add_argument("--tools", type=Path, help="Optional native notes and bullet helpers")
    parser.add_argument("--node", default="node", help="Path to Node.js")
    parser.add_argument("--modules", type=Path, help="Optional path to an existing node_modules directory")
    args = parser.parse_args()
    dest = args.output.resolve()
    if dest == (ROOT / DECK).resolve() or (args.source and dest == args.source.resolve()):
        parser.error("Choose a separate output file to preserve the reviewed deck and template.")
    if dest.suffix.lower() != ".pptx":
        parser.error("Expected a .pptx destination")
    with tempfile.TemporaryDirectory(prefix="defense-") as tmp:
        source = Path(tmp) / "source.pptx"
        if args.source:
            shutil.copyfile(args.source, source)
        else:
            result = subprocess.run(
                ["git", "show", f"{TEMPLATE_REV}:{DECK.as_posix()}"], cwd=ROOT, capture_output=True
            )
            if result.returncode:
                parser.error("Template history unavailable. Supply --source with the original 14-slide PPTX.")
            source.write_bytes(result.stdout)
        output = Path(tmp) / "review.pptx"
        builder = Path(__file__).with_suffix(".mjs")
        if args.modules:
            package = args.modules.resolve() / "@oai" / "artifact-tool"
            entry = subprocess.check_output(
                [args.node, "-p", "require.resolve('@oai/artifact-tool')"], cwd=package.parent.parent.parent,
                text=True
            ).strip()
            script = builder.read_text(encoding="utf-8")
            builder = Path(tmp) / "build.mjs"
            builder.write_text(script.replace("'@oai/artifact-tool'", repr(Path(entry).as_uri())), encoding="utf-8")
        cmd = [args.node, str(builder), str(source), str(output)]
        if args.tools:
            cmd.append(str(args.tools.resolve()))
        subprocess.run(cmd, cwd=ROOT, check=True)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(output, dest)
        print(dest)


if __name__ == "__main__":
    main()
