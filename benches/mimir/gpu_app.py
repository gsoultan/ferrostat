"""Runs ferrostat on an NVIDIA GPU of Modal (https://modal.com), next to other
libraries on the same machine.

    pip install modal
    modal run benches/mimir/gpu_app.py --commit SHA [--what tests,tables] [--gpu L4]

builds that commit of github.com/gsoultan/ferrostat on processors, which is cheaper,
and then runs what is asked for on one GPU:

- `machine`: what the machine is;
- `tests`: the tests of the code for GPUs;
- `clock`: where the GPU's time goes in ferrostat's fits, kernel by kernel;
- `tables`: `examples/against_mimir.rs` and the libraries that `--libraries` names, on
  tables of a million rows, each line as `watch.py` writes it;
- `pictures`: `examples/pictures.rs` and `pictures.py` on CIFAR-10.

`--sh COMMANDS` runs commands of your own there instead, in the checkout, with the
programs in `$BIN` and the tables in `$TABLES`. Modal bills by the second: the whole
takes about half an hour of an L4, which is less than a dollar. The builds, the tables
and the pictures stay in the volume `ferrostat-gpu`.
"""

import os
import subprocess
import sys

import modal

HERE = "/work/ferrostat"
KEPT = "/kept"
LIBRARIES = "xgboost,catboost,pytorch,pytorch_muon,tensorflow"
# Each library with what it needs, apart from the others: they want other versions of
# NVIDIA's. TensorFlow 2.22 doesn't start with NumPy 2.6.
PARTS = {
    "trees": "numpy==2.5.5 xgboost==3.5.0 catboost==1.2.10 nvidia-ml-py",
    "torch": "numpy==2.5.5 torch==2.16.0",
    "tensorflow": "numpy==2.5.5 tensorflow[and-cuda]==2.22.1 keras==3.16.0",
}
PART = {"pytorch": "torch", "pytorch_muon": "torch", "tensorflow": "tensorflow"}

image = (
    modal.Image.from_registry("nvidia/cuda:12.6.3-runtime-ubuntu24.04", add_python="3.12")
    .apt_install("build-essential", "curl", "git")
    .run_commands(
        "curl -fsSL https://sh.rustup.rs | sh -s -- -y --profile minimal",
        "curl -fsSL https://astral.sh/uv/install.sh | sh",
        *(
            f"$HOME/.local/bin/uv venv -q --python 3.12 /own/{name} && "
            f"VIRTUAL_ENV=/own/{name} $HOME/.local/bin/uv pip install -q {what!s}".replace("[", r"\[").replace("]", r"\]")
            for name, what in PARTS.items()
        ),
    )
    # What NVIDIA's tools ask for, for the counters of `watch.py`.
    .env({"NVIDIA_DRIVER_CAPABILITIES": "compute,utility"})
)
app = modal.App("ferrostat-gpu", image=image)
volume = modal.Volume.from_name("ferrostat-gpu", create_if_missing=True)


def shell(commands, commit):
    """Runs commands in the checkout, and shows what they write as they do."""
    os.makedirs(HERE, exist_ok=True)
    more = {
        "PATH": f"{os.path.expanduser('~')}/.cargo/bin:{os.environ['PATH']}",
        "BIN": f"{KEPT}/bin/{commit}",
        "TABLES": f"{KEPT}/tables",
        "PICTURES": f"{KEPT}/pictures",
        "TF_FORCE_GPU_ALLOW_GROWTH": "true",
        "DEVICE": "cuda",
    }
    done = subprocess.run(["bash", "-c", f"set -o pipefail\n{commands}"], cwd=HERE, env={**os.environ, **more})
    return done.returncode


def checkout(commit):
    return (
        "test -d .git || git init -q .; "
        f"git fetch -q --depth 1 https://github.com/gsoultan/ferrostat {commit} && git checkout -qf FETCH_HEAD"
    )


@app.function(cpu=16.0, memory=16384, timeout=1800, volumes={KEPT: volume})
def build(commit: str) -> int:
    code = shell(
        f"""set -e
        test -x $BIN/pictures && exit 0
        {checkout(commit)}
        cargo build --release --examples 2>&1 | tail -n 3
        test=$(cargo test --release --lib --no-run 2>&1 | tee /dev/stderr | sed -n 's/.*(\\(target[^)]*\\)).*/\\1/p')
        mkdir -p $BIN
        cp $test $BIN/tests
        cp target/release/examples/{{against_mimir,networks,pictures}} $BIN/
        test -f $TABLES/three_classes.bin || $BIN/against_mimir make $TABLES 1000000
        """,
        commit,
    )
    volume.commit()
    return code


@app.function(gpu="L4", cpu=4.0, memory=32768, timeout=5400, volumes={KEPT: volume})
def run(commit: str, commands: str) -> int:
    code = shell(f"{checkout(commit)} || exit 1\n{commands}", commit)
    volume.commit()
    return code


def commands(what, libraries, repeats):
    """What to run for each of the things asked for."""
    watch = "/own/trees/bin/python benches/mimir/watch.py"
    # Everything is read once before, so that no one waits for the volume.
    tables = [
        "mkdir -p /tables && cp $TABLES/*.bin /tables/",
        f"{watch} $BIN/against_mimir gpu /tables {repeats}",
    ]
    for name in filter(None, libraries.split(",")):
        python = f"/own/{PART.get(name, 'trees')}/bin/python"
        tables.append(f"{watch} {python} benches/mimir/libraries.py /tables {repeats} {name}")
    cifar = "https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz"
    pictures = [
        f"test -d $PICTURES || (mkdir -p $PICTURES && curl -fsSL {cifar} | tar -C $PICTURES -xz)",
        "mkdir -p /pictures && cp -r $PICTURES/* /pictures/",
    ]
    for widths in ("32,64,128", "64,256,256"):
        pictures.append(f"$BIN/pictures /pictures cifar device=cuda warm=1 widths={widths}")
        for inner in (0, 1):
            pictures.append("/own/torch/bin/python benches/mimir/pictures.py /pictures cifar pytorch "
                            f"device=cuda warm=1 type=float16 inner={inner} widths={widths}")
    clock = [
        "export FERROSTAT_CLOCK=1",
        "ONLY=friedman/,three_classes/boosted $BIN/against_mimir gpu /tables 1",
        "$BIN/pictures /pictures cifar device=cuda warm=1 epochs=2",
        "unset FERROSTAT_CLOCK",
    ]
    return "\n".join({
        "machine": "nvidia-smi; lscpu | head -n 20; nproc; ldconfig -p | grep -E 'nvrtc|cublas'",
        "tests": "$BIN/tests engine::gpu cnn::forged mlp::forged --nocapture --test-threads 1",
        "tables": "\n".join(tables),
        "pictures": "\n".join(pictures),
        "clock": "\n".join(tables[:1] + pictures[:2] + clock),
    }[part] for part in what.split(","))


@app.local_entrypoint()
def main(
    commit: str,
    what: str = "machine,tests,clock,tables,pictures",
    libraries: str = LIBRARIES,
    repeats: int = 3,
    gpu: str = "L4",
    sh: str = "",
):
    if build.remote(commit):
        sys.exit("the build failed")
    sys.exit(run.with_options(gpu=gpu).remote(commit, sh or commands(what, libraries, repeats)))
