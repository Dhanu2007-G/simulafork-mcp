"""Bundle just the research code and synthetic inputs inside private GPU notebooks."""

import ast
import base64
import hashlib
import io
import json
import zipfile
from pathlib import Path


def build():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name in ("eval", "simulafork", "migrations"):
            for path in sorted(Path(name).rglob("*")):
                if path.suffix in {".py", ".sql"}:
                    z.writestr(
                        zipfile.ZipInfo(path.as_posix()), path.read_bytes(), zipfile.ZIP_DEFLATED
                    )
    digest = hashlib.sha256(buf.getvalue()).hexdigest()
    encoded = base64.b64encode(buf.getvalue()).decode()
    setup = """import sys, subprocess, os, hashlib, io, zipfile, base64, pathlib
import torch
print('runtime',sys.version,torch.__version__,torch.version.cuda,torch.cuda.device_count(),flush=True)
import socket
for host in ('pypi.org','huggingface.co'):
    socket.getaddrinfo(host,443)
if not torch.cuda.is_available():
    assert pathlib.Path('/kaggle/working').exists(), 'Select a hosted GPU'
    os.environ['SFK_KAGGLE_CPU']='1'
assert sys.version_info >= (3,11)
base=pathlib.Path('/kaggle/working')
root=(base if base.exists() else pathlib.Path('/content')) / 'sfk-pilot'
root.mkdir(exist_ok=True)
os.chdir(root)
os.environ.update(MAX_API_USD='0',SIMULAFORK_FREE_ONLY='1',HF_HUB_DISABLE_TELEMETRY='1')
subprocess.run([sys.executable,'-m','pip','install','--retries','1','-q','mcp==2.3.0','httpx==0.29.0',
'jsonschema==4.26.0','pydantic==2.14.4','pydantic-settings==2.16.4','pyyaml==6.0.4',
'rfc8785==0.1.4','starlette==1.10.0','uvicorn==0.56.0','transformers==5.18.0',
'accelerate==1.16.0'],check=True)
"""
    setup += f"payload=base64.b64decode({encoded!r})\n"
    setup += f"assert hashlib.sha256(payload).hexdigest()=={digest!r}\n"
    setup += """zipfile.ZipFile(io.BytesIO(payload)).extractall(root)
def run(model, limit):
    subprocess.run([sys.executable,'-m','eval.pilot','--model',model,'--limit',str(limit)],check=True)
run('scripted', 2)
"""
    pilot = """models=['Qwen/Qwen3-4B-Instruct-2507','HuggingFaceTB/SmolLM3-3B']
if os.getenv('SFK_KAGGLE_CPU'):
    models=['Qwen/Qwen2.5-0.5B-Instruct']
run(models[0],2)
"""
    full = """for name in models:
    run(name,2 if os.getenv('SFK_KAGGLE_CPU') else 12)
"""
    export = """import shutil
archive = shutil.make_archive(str(root.parent/'pilot-results'),'zip',root/'results'/'pilot')
print('EXPORTED:', archive, flush=True)
try:
    from google.colab import files
    files.download(archive)
except Exception as exc:
    print('Manual download available at:', archive, exc, flush=True)
"""
    for platform in ("kaggle", "colab"):
        cells = [
            dict(
                cell_type="markdown",
                metadata={},
                source=[
                    f"# SimulaFork | {platform.title()} GPU pilot\\n".replace("\\n", "\n"),
                    "Use a private free GPU session. Includes source and migrations. "
                    "Enable internet for dependencies and model weights. No API keys. "
                    "Run setup, check the 12-episode pilot, then run the full two-model cell. "
                    "Export before disconnecting. The last cell also exports incomplete runs. "
                    "Previously exercised synthetic tasks. Treat results as exploratory.",
                ],
            )
        ]
        for code in (setup, pilot, full, export):
            ast.parse(code)
            cells.append(
                dict(
                    cell_type="code",
                    execution_count=None,
                    metadata={},
                    outputs=[],
                    source=code.splitlines(True),
                )
            )
        target = Path("notebooks") / (platform + "_research.ipynb")
        target.parent.mkdir(exist_ok=True)
        target.write_text(
            json.dumps(
                dict(
                    nbformat=4,
                    nbformat_minor=4,
                    metadata={
                        "accelerator": "GPU",
                        "kernelspec": {
                            "display_name": "Python 3",
                            "name": "python3",
                            "language": "python",
                        },
                    },
                    cells=cells,
                )
            )
        )


if __name__ == "__main__":
    build()
