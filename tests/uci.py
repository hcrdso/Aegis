"""checks how the engine handles unusual valid uci input"""
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path


class Engine:
    def __init__(self, executable: Path, folder: Path | None = None, name: str | None = None):
        self.process = subprocess.Popen([name or str(executable)], executable=str(executable), cwd=folder or executable.parent,
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf-8", errors="replace")
        self.lines: queue.Queue[str] = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.process.stdout:
            self.lines.put(line.strip())

    def send(self, *commands: str):
        self.process.stdin.write("".join(command + "\n" for command in commands))
        self.process.stdin.flush()

    def wait_for(self, prefix: str, seconds: float = 10) -> tuple[list[str], bool]:
        received, deadline = [], time.monotonic() + seconds
        while (left := deadline - time.monotonic()) > 0:
            try:
                received.append(self.lines.get(timeout=left))
            except queue.Empty:
                break
            if received[-1].startswith(prefix):
                return received, True
        return received, False

    def ask(self, *commands: str, until: str) -> tuple[list[str], bool]:
        self.send(*commands)
        return self.wait_for(until)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        try:
            self.send("quit")
            self.process.wait(5)
        except (OSError, subprocess.TimeoutExpired):
            self.process.kill()


def has_error(lines: list[str]) -> bool:
    return any("Error" in line for line in lines)


CLOCK_POSITIONS = ("rnbqkbnr/p2pp1pp/2p2p2/8/1p6/6PN/PPPPPP1P/RNBQKB1R w KQkq - 0 5", "rnbqkbnr/p1pp2pp/5p2/4p3/pP2P1P1/8/2PP1P1P/RNBQKBNR w KQkq e6 0 5",
                   "rnbqk2r/pp1pppbp/2p2n2/6p1/1P5P/3P1P2/PBP1P1P1/RN1QKBNR b KQkq - 2 5", "rnbqkb1r/pp1p1p1p/2p4n/2P1p1p1/1P6/6P1/P2PPP1P/RNBQKBNR w KQkq - 0 5")


def main() -> int:
    source = Path(sys.argv[1]).resolve()
    failures = 0

    def report(name: str, passed: bool):
        nonlocal failures
        failures += not passed
        print(("PASS " if passed else "FAIL ") + name)

    longest = 0.0
    with Engine(source) as engine:
        for fen in CLOCK_POSITIONS:
            engine.ask("ucinewgame", "isready", until="readyok")
            begin = time.monotonic()
            engine.ask(f"position fen {fen}", "go wtime 1000 btime 1000 movestogo 2", until="bestmove")
            longest = max(longest, time.monotonic() - begin)
    report("time left for the moves before the control", longest < 0.87)
    for name, command in {"negative clock": "go wtime -15 btime 1000 winc 100 binc 100", "unknown go parameter": "go movetime 50 foo",
                          "illegal search move": "go movetime 50 searchmoves e2e5", "search moves before a limit": "go searchmoves e2e4 movetime 50"}.items():
        with Engine(source) as engine:
            report(name, engine.ask("position startpos", command, until="bestmove")[1])
    with Engine(source) as engine:
        lines, finished = engine.ask("position startpos", "go depth 1 searchmoves e2e5", until="bestmove")
        report("empty move restriction", finished and lines[-1] == "bestmove 0000")
        fen = "k7/8/1QK5/8/8/8/7P/8 w - - 0 1"
        lines, finished = engine.ask("position fen " + fen, "go depth 1 searchmoves b6c7", until="bestmove")
        report("stalemate at the search horizon", finished and any("score cp 0 " in line for line in lines))
        lines, finished = engine.ask("position fen " + fen.replace("0 1", "99 1"), "go depth 1 searchmoves b6b7", until="bestmove")
        report("checkmate takes priority over the fifty-move rule", finished and any("score mate 1 " in line for line in lines))
        fen = "7k/8/5b2/8/3b4/2B5/1B6/K7 w - - 0 1"
        lines, finished = engine.ask("position fen " + fen, "go depth 1", until="bestmove")
        report("same-color bishops remain a draw with promoted material", finished and any("score cp 0 " in line for line in lines))
    with Engine(source) as engine:
        engine.send("position startpos", "go ponder wtime 200 btime 200")
        early = engine.wait_for("bestmove", 1)[1]
        report("pondering waits for ponderhit", not early and engine.ask("ponderhit", until="bestmove")[1])
        engine.send("position startpos", "go ponder wtime 200 btime 200")
        report("pondering stops", engine.ask("stop", until="bestmove")[1])
        engine.send("position fen 7k/5QQ1/8/8/8/8/8/K7 b - - 0 1", "go infinite")
        early = engine.wait_for("bestmove", 0.5)[1]
        report("infinite search waits for stop without legal moves", not early and engine.ask("stop", until="bestmove 0000")[1])
    with Engine(source) as engine:
        engine.send("setoption name Threads value 4", "position startpos", "go infinite")
        started = engine.wait_for("info depth", 10)[1]
        engine.send("setoption name EvalFile value " + str(source.parent / "aegis.nnue"), "isready")
        lines, ready = engine.wait_for("readyok", 10)
        report("network reload waits for search workers", started and ready and any(line.startswith("bestmove ") for line in lines)
               and any("Loaded" in line for line in lines))
    with Engine(source) as engine:
        engine.send("position startpos", "go infinite")
        started = engine.wait_for("info depth", 10)[1]
        engine.send("go nodes 6000")
        first, stopped = engine.wait_for("bestmove", 10)
        second, finished = engine.wait_for("bestmove", 10)
        report("new search stops and joins the previous search", started and stopped and finished
               and first[-1].startswith("bestmove ") and second[-1].startswith("bestmove "))
    for fen in ("4k3/8/8/8/8/8/4P3/4K3 w KQkq - 0 1", "4k3/8/8/8/8/8/4P3/4K3 w - - 0 0", "4k3/8/8/8/4P3/8/8/4K3 w - e3 0 1", "4k3/8/8/8/8/8/4P3/4K3 w - - - -"):
        with Engine(source) as engine:
            report("accepts " + fen, not has_error(engine.ask("position fen " + fen, "d", until="Fen")[0]))
    with Engine(source) as engine:
        report("refuses a position with the king en prise", has_error(engine.ask("position fen 7k/8/8/8/8/8/8/K6R w - - 0 1", "d", until="Fen")[0]))
    with Engine(source) as engine:
        lines, _ = engine.ask("position startpos", "go nodes 400000", until="bestmove")
        nodes = [int(line.split(" nodes ")[1].split()[0]) for line in lines if " nodes " in line]
        report("last line counts every node", bool(nodes) and nodes[-1] >= 400000)
    with Engine(source) as engine:
        engine.send("setoption name Level value 1", "position startpos")
        answers = [engine.ask("go movetime 2000", until="bestmove") for _ in range(20)]
        moves = {lines[-1].split()[1] for lines, _ in answers}
        legal = {file + "2" + file + rank for file in "abcdefgh" for rank in "34"} | {"b1a3", "b1c3", "g1f3", "g1h3"}
        report("the lowest level varies its moves", all(finished for _, finished in answers) and len(moves) > 2 and moves <= legal
               and all("info depth 1 " in lines[-2] for lines, _ in answers))
        lines, _ = engine.ask("setoption name Level value 8", "go depth 9", until="bestmove")
        report("full strength comes back after a lower level", not has_error(lines) and lines[-2].startswith("info depth 9 "))
    with Engine(source) as engine:
        lines, finished = engine.ask("setoption name MultiPV value 3", "position startpos", "go nodes 6000", until="bestmove")
        last = [line.split() for line in lines if line.startswith("info depth ")][-3:]
        report("interrupted analysis keeps a complete set of lines",
               finished and len(last) == 3 and len({line[2] for line in last}) == 1
               and [line[line.index("multipv") + 1] for line in last] == ["1", "2", "3"]
               and len({line[line.index("pv") + 1] for line in last}) == 3
               and last[0][last[0].index("pv") + 1] == lines[-1].split()[1])

    with tempfile.TemporaryDirectory(prefix="aegis-uci-", ignore_cleanup_errors=True) as temporary:
        folder = Path(temporary)
        network = source.parent / "aegis.nnue"
        with Engine(source, folder, "aegis") as engine:
            report("finds its network from another folder", any("NNUE" in line for line in engine.ask("eval", until="info string Evaluation")[0]))
        with Engine(source, folder) as engine:
            report("network name relative to the program", not has_error(engine.ask("setoption name EvalFile value aegis.nnue", "isready", until="readyok")[0]))
        accented = folder / "network  \u00e9 \u8c61"
        accented.mkdir()
        shutil.copy(network, accented / "alternate.nnue")
        with Engine(source) as engine:
            report("network path with accents, symbols and double spaces", not has_error(engine.ask(f"setoption name EvalFile value {accented / 'alternate.nnue'}", "isready", until="readyok")[0]))
        alone = folder / source.name
        shutil.copy(source, alone)
        with Engine(alone, folder) as engine:
            report("warns when the network is missing", has_error(engine.ask("isready", until="readyok")[0]))
    return failures != 0


if __name__ == "__main__":
    raise SystemExit(main())
