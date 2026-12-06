"""Exercise an installed wheel outside the checkout, without providers or model downloads."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

SMOKE = """
import json
import os
from pathlib import Path
import numpy as np
import policypilot
from policypilot.agent.graph import ask
from policypilot.retrieval.local_chroma import LocalChromaVectorStore

target = Path(os.environ['WHEEL_TARGET']).resolve()
assert Path(policypilot.__file__).resolve().is_relative_to(target)
class Embedder:
    def encode(self, texts, **kwargs):
        return np.array([[1., 0., 1.] for _ in texts])
class Model:
    def complete(self, system, messages):
        if system.startswith("You turn a user's question"):
            return json.dumps({'search_query': 'supplier risk', 'ticker': 'AAPL'})
        return 'Apple reports supplier risk [1].'
store = LocalChromaVectorStore(persist_dir='chroma', embedder=Embedder())
store.upsert(['a', 'b'], ['Apple supplier risk.', 'Microsoft supplier risk.'],
             [{'ticker': 'AAPL'}, {'ticker': 'MSFT'}])
store = LocalChromaVectorStore(persist_dir='chroma', embedder=Embedder())
result = ask(Model(), store, 'What risks does Apple report?')
assert result['grounded'] is True
assert len(result['results']) == 1
assert result['results'][0].metadata['ticker'] == 'AAPL'
assert result['final_answer'] == 'Apple reports supplier risk [1].'
print('Installed wheel: persistent Chroma, scoped retrieval and compiled graph passed')
"""


def main():
    wheel = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory(prefix="policypilot-wheel-") as root:
        target = Path(root) / "installed"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--no-deps",
                "--target",
                str(target),
                str(wheel),
            ],
            check=True,
        )
        env = {
            **os.environ,
            "PYTHONPATH": str(target),
            "WHEEL_TARGET": str(target),
            "HF_HUB_OFFLINE": "1",
            "LANGSMITH_TRACING": "false",
            "LANGCHAIN_TRACING_V2": "false",
        }
        subprocess.run([sys.executable, "-c", SMOKE], cwd=root, env=env, check=True, timeout=60)


if __name__ == "__main__":
    main()
