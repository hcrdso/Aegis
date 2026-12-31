"""Compares how deep and how fast engines search a fixed number of nodes."""
import argparse
import json
import pathlib
import statistics
import subprocess

import chess
import chess.engine

POSITIONS = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 4 8",
    "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "5rk1/1p3ppp/p1nq4/3p4/3P1B2/2P2Q2/PP3PPP/R5K1 w - - 0 1",
    "8/5pk1/3p2p1/2pP3p/2P1P2P/5PP1/5K2/8 w - - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "rnbqkb1r/1p2pppp/p2p1n2/8/3NP3/2N5/PPP2PPP/R1BQKB1R w KQkq - 0 6",
    "rnbqkb1r/ppp2ppp/4pn2/3p4/3PP3/2N5/PPP2PPP/R1BQKBNR w KQkq - 2 4",
    "rn1qkbnr/pp2pppp/2p5/5b2/3PN3/8/PPP2PPP/R1BQKBNR w KQkq - 1 5",
    "rnbqkb1r/ppp2ppp/4pn2/3p4/2PP4/2N5/PP2PPPP/R1BQKBNR w KQkq - 2 4",
]


def search(engine, fen, nodes):
    best = None
    with engine.analysis(chess.Board(fen), chess.engine.Limit(nodes=nodes), game=object()) as analysis:
        for info in analysis:
            if "depth" in info and "pv" in info and not info.get("lowerbound") and not info.get("upperbound"):
                if best is None or info["depth"] >= best["depth"]:
                    best = info
    return {"fen": fen, "depth": best["depth"], "nps": best.get("nps", 0), "move": best["pv"][0].uci()}


def measure(name, path, budgets):
    engine = chess.engine.SimpleEngine.popen_uci(path, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    try:
        engine.configure({"Threads": 1, "Hash": 32})
        results = []
        for nodes in budgets:
            rows = [search(engine, fen, nodes) for fen in POSITIONS]
            depth = statistics.median(row["depth"] for row in rows)
            speed = statistics.median(row["nps"] for row in rows)
            print(f"{name}, {nodes:,} nodes: median depth {depth}, {speed:,.0f} nodes per second", flush=True)
            results.append({"nodes": nodes, "median_depth": depth, "median_nps": speed, "positions": rows})
        return {"engine": name, "results": results}
    finally:
        engine.quit()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engines", nargs="+", metavar="name=path")
    parser.add_argument("--nodes", nargs="+", type=int, default=[100000, 500000])
    parser.add_argument("--output", type=pathlib.Path)
    args = parser.parse_args()
    data = [measure(*engine.split("=", 1), args.nodes) for engine in args.engines]
    if args.output:
        args.output.write_text(json.dumps(data, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
