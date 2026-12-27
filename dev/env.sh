# source dev/env.sh: the tt-metal Python environment, the device settings of the runs on the test PC and MONAI 1.6.2.
# MONAI_SITE: a directory holding monai 1.6.2 (pip install --no-deps --target; upstream.lock.json "monai").
source "$HOME/tt-metal/python_env/bin/activate"
export TT_METAL_HOME="$HOME/tt-metal" TT_LOGGER_LEVEL=error LOGURU_LEVEL=WARNING TT_DISPATCH_CORE_TYPE=worker
_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$_root/code:${MONAI_SITE:-$HOME/jobs/monai/site}${PYTHONPATH:+:$PYTHONPATH}"
export MONAI_PACK_BUNDLES="${MONAI_PACK_BUNDLES:-$_root/refs/bundles}"
unset _root
