"""Runs ferrostat against mimir on Modal: modal run benches/mimir/modal_app.py

Uses 8 physical cores for a few minutes. Options: --ferrostat and --mimir
name the commits, --rows the size of the tables.
"""

import subprocess

import modal

image = (
    modal.Image.from_registry("rust:1-bookworm")
    .apt_install("git", "curl", "python3", "python3-pip")
    .run_commands(
        "curl -fsSL https://go.dev/dl/go1.27.4.linux-amd64.tar.gz | tar -C /usr/local -xz"
    )
)
app = modal.App("ferrostat-against-mimir", image=image)


@app.function(cpu=8.0, memory=16384, timeout=1800)
def bench(ferrostat: str, mimir: str, rows: int) -> str:
    def sh(command: str) -> str:
        done = subprocess.run(
            ["bash", "-c", "set -eo pipefail; export PATH=$PATH:/usr/local/go/bin:/usr/local/cargo/bin; " + command],
            capture_output=True,
            text=True,
        )
        if done.returncode:
            raise RuntimeError(command + "\n" + done.stdout + done.stderr[-4000:])
        return done.stdout

    for name, commit in [("ferrostat", ferrostat), ("mimir", mimir)]:
        sh(
            f"mkdir -p /work/{name} && cd /work/{name} && git init -q . && "
            f"git fetch -q --depth 1 https://github.com/gsoultan/{name} {commit} && "
            "git checkout -q FETCH_HEAD"
        )
    sh("cd /work/ferrostat && cargo build --release --example against_mimir")
    sh("cd /work/ferrostat/benches/mimir && go build -o /work/mimir-bench .")
    run = "/work/ferrostat/target/release/examples/against_mimir"
    sh(f"{run} make /work/tables {rows}")
    out = sh("grep -m1 'model name' /proc/cpuinfo; nproc")
    out += sh(f"{run} run /work/tables 3")
    return out + sh("/work/mimir-bench /work/tables 3")


@app.local_entrypoint()
def main(ferrostat: str = "main", mimir: str = "main", rows: int = 1_000_000):
    print(bench.remote(ferrostat, mimir, rows))
