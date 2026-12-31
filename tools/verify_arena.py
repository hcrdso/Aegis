"""checks saved arena games against legal moves and match scores"""
import argparse
import concurrent.futures
import json
from collections import Counter
from pathlib import Path

import chess
import chess.pgn

DRAWS = {"threefold repetition", "fifty moves", "insufficient material", "stalemate", "adjudication", "ply limit"}


def verify(path):
    data = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    totals, reasons, openings = Counter(), Counter(), Counter()
    with path.open(encoding="utf-8") as source:
        while (game := chess.pgn.read_game(source)) is not None:
            headers, board = game.headers, game.board()
            where = f"{path.name}, round {headers.get('Round')}"
            if game.errors:
                raise ValueError(f"{where}: {game.errors}")
            players = headers["White"], headers["Black"]
            if set(players) != {data["candidate"], data["opponent"]}:
                raise ValueError(f"{where}: unexpected players {players}")
            openings[headers["FEN"], players[0]] += 1
            for move in game.mainline_moves():
                if move not in board.legal_moves:
                    raise ValueError(f"{where}: illegal move {move} in {board.fen()}")
                board.push(move)
            result, reason = headers["Result"], headers["Termination"]
            if board.is_checkmate() and result != ("0-1" if board.turn else "1-0"):
                raise ValueError(f"{where}: {result} does not match the checkmate on the board")
            if reason == "checkmate" and not board.is_checkmate():
                raise ValueError(f"{where}: {reason} does not match the final position")
            if board.is_stalemate() and result != "1/2-1/2":
                raise ValueError(f"{where}: {result} after stalemate")
            if reason in DRAWS - {"adjudication"} and result != "1/2-1/2":
                raise ValueError(f"{where}: {result} by {reason}")
            points = .5 if result == "1/2-1/2" else float((result == "1-0") == (players[0] == data["candidate"]))
            totals[points] += 1
            reasons[reason] += 1
    for (fen, white), count in openings.items():
        if count != openings[fen, data["opponent"] if white == data["candidate"] else data["candidate"]]:
            raise ValueError(f"{path.name}: the opening {fen} was not played with both colors")
    if [totals[1], totals[.5], totals[0]] != [data["wins"], data["draws"], data["losses"]]:
        raise ValueError(f"{path.name}: the score does not match the record")
    games = sum(totals.values())
    if abs(data["score"] - (totals[1] + .5*totals[.5])/games) > 1e-3:
        raise ValueError(f"{path.name}: wrong percentage")
    return f"{path.name}: {games} games, +{totals[1]} ={totals[.5]} -{totals[0]}, {dict(reasons.most_common())}"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", nargs="+", type=Path, help="PGN files, or folders that hold them")
    files = [f for path in p.parse_args().paths for f in (sorted(path.glob("*.pgn")) if path.is_dir() else [path])]
    with concurrent.futures.ProcessPoolExecutor(min(4, len(files) or 1)) as pool:
        for line in pool.map(verify, files):
            print(line)
