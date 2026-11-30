#!/usr/bin/env bash
# Provision only the private Python/TBE/operator smoke stack; never edit CANN.
# Run on a verified, explicitly leased Ascend 910A host, not on the client.
set -euo pipefail
root=${1:?usage: bootstrap_npu_probe.sh /absolute/new/workdir}
[[ $# == 1 && "$root" == /* && "$root" != / && ! -e "$root" && ! -L "$root" ]] || {
  printf '%s\n' 'Expected a new, absolute private work directory.' >&2; exit 2;
}
[[ $(uname -s) == Linux && $(uname -m) == aarch64 ]] || {
  printf '%s\n' 'The pinned runtime archive targets aarch64 Linux only.' >&2; exit 2;
}
[[ -d $(dirname "$root") && $(realpath -- "$root") == "$root" ]] || {
  printf '%s\n' 'Use a canonical path in a durable filesystem, not a symlink.' >&2; exit 2;
}
case "$root" in
  /tmp/*|/dev/shm/*|/usr/*|/root/*) printf '%s\n' 'Choose private durable scratch, not a toolkit or temporary RAM filesystem.' >&2; exit 2 ;;
esac
[[ -r /usr/local/Ascend/cann-9.2.0/set_env.sh ]] || { echo 'Missing CANN 9.2.0' >&2; exit 2; }
umask 077
mkdir -- "$root"
cd "$root"
mkdir tmp cache home
export TMPDIR="$root/tmp" PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1
export HOME="$root/home" XDG_CACHE_HOME="$root/cache"
archive=python-3.12.16.tar.gz
url=https://github.com/astral-sh/python-build-standalone/releases/download/20261124/cpython-3.12.16%2B20261124-aarch64-unknown-linux-gnu-install_only.tar.gz
curl --noproxy '*' --fail --location --retry 2 --retry-delay 2 --connect-timeout 15 --max-time 300 --proto '=https' --proto-redir '=https' "$url" -o "$archive"
printf '%s  %s\n' '2e6b3576f96d5b8861e4c265ea6db3d19eb24027bbd6c22f044544989444b20b' "$archive" | sha256sum --check --strict
# Verify archive containment before extract. The digest above pins the publisher's archive.
if ! tar -tzf "$archive" | awk '$0 !~ /^python(\/|$)/ || $0 ~ /(^|\/)\.\.(\/|$)/ {bad=1} END {exit bad}' ; then
  echo 'Archive has an unexpected member path' >&2; exit 1
fi
tar --no-same-owner --no-same-permissions -xzf "$archive"
py="$root/python/bin/python3.12"
"$py" --version
"$py" -I -m venv "$root/venv"
vpy="$root/venv/bin/python"
# CPU PyTorch is intentional: all tensor execution uses the explicit torch_npu
# backend below. Capture exact selected wheel versions via the pip freeze receipt.
"$vpy" -I -m pip install --timeout 25 --retries 2 --index-url https://download.pytorch.org/whl/cpu 'torch==2.10.0'
# Preserve NumPy's working CANN/Torch ABI across the private Python and TBE code.
"$vpy" -I -m pip install --timeout 25 --retries 2 --index-url https://pypi.org/simple \
  'torch-npu==2.10.0.post7' 'numpy==2.2.6' 'scipy==1.18.1' 'sympy==1.14.0' \
  'attrs==25.3.0' 'decorator==5.3.2' 'cffi==2.1.1' 'PyYAML==6.0.4' 'psutil==7.2.2' 'absl-py==0.12.0'
"$vpy" -I -m pip check
"$vpy" -I -m pip freeze --all > pip-freeze.txt
printf '%s\n' 'CANN/TBE startup not validated yet; run the isolated operator probe next.'
