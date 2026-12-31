import argparse
import json
import pathlib
import subprocess


def read_until(process, prefix):
    lines = []
    while True:
        line = process.stdout.readline()
        if not line:
            raise RuntimeError("engine stopped before finishing vector verification")
        line = line.strip()
        lines.append(line)
        if line.startswith(prefix):
            return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", required=True, type=pathlib.Path)
    parser.add_argument("--network", required=True, type=pathlib.Path)
    parser.add_argument("--vectors", required=True, type=pathlib.Path)
    args = parser.parse_args()
    vectors = json.loads(args.vectors.read_text(encoding="utf-8"))
    process = subprocess.Popen([str(args.engine.resolve())], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               text=True, encoding="utf-8", errors="replace",
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        process.stdin.write("uci\n")
        process.stdin.flush()
        read_until(process, "uciok")
        process.stdin.write(f"setoption name EvalFile value {args.network.resolve()}\nisready\n")
        process.stdin.flush()
        read_until(process, "readyok")
        errors = []
        for vector in vectors:
            process.stdin.write(f"position fen {vector['fen']}\neval\n")
            process.stdin.flush()
            score = None
            while True:
                line = process.stdout.readline()
                if not line:
                    raise RuntimeError("engine stopped during vector verification")
                line = line.strip()
                if line.startswith("info string NNUE:"):
                    score = int(line.split(":",1)[1].split()[0])
                if line.startswith("info string Evaluation:"):
                    if score is None:
                        raise RuntimeError("engine did not report an NNUE score")
                    errors.append(abs(score - int(vector["expected"] * 100 / 390)))
                    break
        print(f"verified {len(errors)} vectors with maximum error {max(errors, default=0)} centipawns")
        if max(errors, default=0) > 1:
            raise SystemExit("network export does not match the trainer vectors")
    finally:
        process.stdin.write("quit\n")
        process.stdin.flush()
        process.wait(timeout=20)


if __name__ == "__main__":
    main()
