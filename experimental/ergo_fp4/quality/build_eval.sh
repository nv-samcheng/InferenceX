#!/usr/bin/env bash
set -eo pipefail
umask 077
[[ $(uname -m) == aarch64 ]]
here=$(cd -- "$(dirname -- "$0")" && pwd)
if [[ $# != 3 ]]; then
    echo "Usage: build_eval.sh IX_ROOT BUILD_DIR OUT_DIR" >&2
    exit 2
fi
source "$1/benchmarks/check_env.sh"
work=$2
out=$3
check_env_vars work out
mkdir -p "$work" "$out"
out=$(realpath "$out")
cd "$work"
test ! -e "$out/runtime.tar"
export HOME="$PWD/home" TMPDIR="$PWD/tmp" UV_CACHE_DIR="$PWD/uv-cache"
export UV_PYTHON_INSTALL_DIR="$PWD/python" UV_PYTHON_BIN_DIR="$PWD/pythonbin"
export UV_HTTP_TIMEOUT=120 UV_HTTP_RETRIES=3 UV_LINK_MODE=copy UV_CONCURRENT_DOWNLOADS=4
export UV_CONCURRENT_BUILDS=2 UV_CONCURRENT_INSTALLS=2
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV
mkdir -p "$HOME" "$TMPDIR" "$UV_PYTHON_INSTALL_DIR" "$UV_PYTHON_BIN_DIR"

ref=b315ef3b05176acc9732bb7fdec116abe1ecc476
[[ -f lm-eval.tar.gz ]] || curl -fSsL --retry 3 "https://codeload.github.com/EleutherAI/lm-evaluation-harness/tar.gz/$ref" -o lm-eval.tar.gz
echo 'a491d61ca6741cdd792d538c72065bdd0f4e0729a15c17f5c451d7363c0b94ae  lm-eval.tar.gz' | sha256sum -c -
[[ -f uv.whl ]] || curl -fSsL --retry 3 https://files.pythonhosted.org/packages/c0/6d/7b67b9def9b7f3fa40141c2fba461f33e88d3c55f0be90e55c77386b201d/uv-0.14.0-py3-none-manylinux_2_28_aarch64.whl -o uv.whl
echo '48006965143d897c13ea391911db5611305bddbfb87cd3703ee5ffe72515a471  uv.whl' | sha256sum -c -
python3 -c 'import zipfile,pathlib; z=zipfile.ZipFile("uv.whl"); f,=[n for n in z.namelist() if n.endswith("/scripts/uv")];pathlib.Path("uv").write_bytes(z.read(f))'
chmod 700 uv
./uv --version
./uv python install --no-config 3.12.16
test ! -e venv
./uv venv --no-config --relocatable --managed-python --python 3.12.16 venv
py=./venv/bin/python
"$py" -V
test -r "$here/eval-requirements.txt"
./uv pip install --no-config --index-url https://pypi.org/simple --torch-backend=cpu --python "$py" \
    "lm-eval[api,hf] @ file://$PWD/lm-eval.tar.gz#sha256=a491d61ca6741cdd792d538c72065bdd0f4e0729a15c17f5c451d7363c0b94ae" 'huggingface-hub>=1.5,<2' 'datasets==5.2.0' \
    'torch==2.15.0' 'transformers==5.22.1' 'pydantic==2.14.2' 'pyyaml==6.0.3' -c "$here/eval-requirements.txt"
./uv pip check --python "$py"
./uv pip freeze --python "$py" | sed '/^lm-eval @ /d' > installed.txt
"$py" -I -B -c 'import datasets,transformers,torch;from lm_eval.models.openai_completions import LocalChatCompletion;print(datasets.__version__,transformers.__version__,torch.__version__)'
python_dir=$(basename "$(dirname "$(dirname "$(readlink -f "$py")")")")
printf '%s\n' "$python_dir" > python-dir.txt
sha256sum lm-eval.tar.gz uv.whl > sources.sha256
tar --exclude='__pycache__' --exclude='*.pyc' --exclude='.cache' --exclude='.lock' --exclude='venv/bin/python' \
    -cf "$out/runtime.tar" venv "python/$python_dir" installed.txt python-dir.txt sources.sha256
cd "$out"
sha256sum runtime.tar | tee runtime.tar.sha256
