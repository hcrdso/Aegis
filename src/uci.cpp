#include "commands.hpp"
#include "nnue.hpp"
#include "search.hpp"
#include "tuning.hpp"
#include "version.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <sstream>

namespace aegis {

namespace {

constexpr int MaxHash = 65536, MaxLines = 256;

std::vector<std::string> words(const std::string& line) {
    std::istringstream input(line);
    std::vector<std::string> result;
    std::string word;
    while (input >> word) result.push_back(word);
    return result;
}

std::string join(const std::vector<std::string>& tokens, std::size_t start, std::size_t end) {
    std::string result;
    for (std::size_t i = start; i < end; ++i) {
        if (i != start) result += ' ';
        result += tokens[i];
    }
    return result;
}

std::string lowercase(std::string value) {
    for (char& c : value) c = char(std::tolower(static_cast<unsigned char>(c)));
    return value;
}

std::filesystem::path utf8_path(const std::string& name) { return std::u8string(name.begin(), name.end()); }

class Engine {
    Board board = start_board();
    std::vector<std::uint64_t> history{board.key};
    std::unique_ptr<TranspositionTable> tt = std::make_unique<TranspositionTable>(32);
    SearchMemory memory;
    std::shared_ptr<SearchControl> control;
    Runner searcher;
    std::string networkError;
    int threads = 1, multiPV = 1, overhead = 20, level = MaxLevel;
    bool waiting = false, ponder = false;

    void finish(bool stop) {
        if (stop && control) control->stop.store(true, std::memory_order_relaxed);
        searcher.wait();
    }

    void fail(const std::string& error) { output("info string Error: " + error); }

    void identify() const {
        output("id name Aegis " + std::string(Version));
        output("id author @wiq1v, @hcrdso, @gagbp");
        output("option name Hash type spin default 32 min 1 max " + std::to_string(MaxHash));
        output("option name Threads type spin default 1 min 1 max 64");
        output("option name MultiPV type spin default 1 min 1 max " + std::to_string(MaxLines));
        output("option name Level type spin default " + std::to_string(MaxLevel) + " min 1 max " + std::to_string(MaxLevel));
        output("option name Move Overhead type spin default 20 min 0 max 5000");
        output("option name Ponder type check default false");
        output("option name Use NNUE type check default true");
        output("option name NNUE Mix type spin default " + std::to_string(network_mix()) + " min 0 max 100");
        output("option name EvalFile type string default aegis.nnue");
        output("option name Clear Hash type button");
        for (const auto& item : tunables())
            output("option name " + std::string(item.name) + " type spin default " + std::to_string(*item.value)
                + " min " + std::to_string(item.minimum) + " max " + std::to_string(item.maximum));
        output("uciok");
    }

    void position(const std::vector<std::string>& tokens) {
        if (tokens.size() < 2) { fail("Missing position"); return; }
        Board next;
        std::string error;
        std::size_t i = 2;
        if (tokens[1] == "startpos") next = start_board();
        else if (tokens[1] == "fen") {
            while (i < tokens.size() && tokens[i] != "moves") ++i;
            if (!Board::from_fen(join(tokens, 2, i), next, error)) { fail(error); return; }
        } else { fail("Expected startpos or fen"); return; }
        std::vector<std::uint64_t> keys{next.key};
        if (i < tokens.size()) {
            if (tokens[i++] != "moves") { fail("Expected moves"); return; }
            for (; i < tokens.size(); ++i) {
                Move m = next.parse_move(tokens[i]);
                if (!m || !next.make(m)) { fail("Illegal move " + tokens[i]); return; }
                keys.push_back(next.key);
            }
        }
        finish(true);
        board = next;
        history = std::move(keys);
    }

    void option(const std::string& line, const std::vector<std::string>& tokens) {
        if (tokens.size() < 3 || tokens[1] != "name") { fail("Invalid setoption syntax"); return; }
        auto separator = std::find(tokens.begin() + 2, tokens.end(), "value");
        auto index = std::size_t(separator - tokens.begin());
        std::string name = lowercase(join(tokens, 2, index));
        // finish search workers before changing shared network state
        finish(true);
        if (name == "clear hash") { tt->clear(); memory.clear(); return; }
        if (name == "use nnue" || name == "ponder") {
            std::string value = index + 1 < tokens.size() ? lowercase(tokens[index + 1]) : "";
            if (value != "true" && value != "false") { fail("Expected true or false"); return; }
            if (name == "ponder") { ponder = value == "true"; return; }
            set_network_enabled(value == "true");
            tt->clear(); memory.clear();
            return;
        }
        if (name == "evalfile") {
            // taken from the line itself, since a folder name can hold several spaces in a row
            std::string error, file;
            if (index + 1 < tokens.size()) {
                const auto first = line.find_first_not_of(" \t", line.find("value") + 5), last = line.find_last_not_of(" \t\r");
                file = line.substr(first, last - first + 1);
            }
            if (file.empty() || !load_network(utf8_path(file), error)) { fail(error.empty() ? "Missing network filename" : error); return; }
            tt->clear(); memory.clear();
            output("info string Loaded " + network_name());
            return;
        }
        int value;
        if (index + 1 >= tokens.size() || !parse_number(tokens[index + 1], value)) { fail("Invalid option value"); return; }
        if (name == "hash" && value >= 1 && value <= MaxHash) {
            tt.reset();
            try { tt = std::make_unique<TranspositionTable>(std::size_t(value)); }
            catch (const std::bad_alloc&) { tt = std::make_unique<TranspositionTable>(32); fail("Could not allocate the hash table, using 32 MB"); }
        } else if (name == "threads" && value >= 1 && value <= 64) threads = value;
        else if (name == "multipv" && value >= 1 && value <= MaxLines) multiPV = value;
        else if (name == "level" && value >= 1 && value <= MaxLevel) level = value;
        else if (name == "move overhead" && value >= 0 && value <= 5000) overhead = value;
        else if (name == "nnue mix" && value >= 0 && value <= 100) { set_network_mix(value); tt->clear(); memory.clear(); }
        else {
            for (const auto& item : tunables()) if (lowercase(std::string(item.name)) == name) {
                if (value < item.minimum || value > item.maximum) {
                    fail("Option value is outside its supported range: " + name);
                    return;
                }
                *item.value = value;
                tt->clear();
                memory.clear();
                return;
            }
            fail("Unsupported option or value: " + name);
        }
    }

    void go(const std::vector<std::string>& tokens) {
        finish(true);
        SearchLimits limits;
        limits.threads = threads;
        limits.multiPV = multiPV;
        limits.level = level;
        std::int64_t whiteTime = -1, blackTime = -1, whiteInc = 0, blackInc = 0, movesToGo = 0, moveTime = -1;
        bool fixedDepth = false;
        for (std::size_t i = 1; i < tokens.size(); ++i) {
            const std::string& name = tokens[i];
            if (name == "infinite") { limits.infinite = true; continue; }
            if (name == "ponder") { limits.ponder = true; continue; }
            if (name == "searchmoves") {
                limits.restricted = true;
                while (i + 1 < tokens.size()) {
                    const auto& token = tokens[i + 1];
                    Move m = board.parse_move(token);
                    if (!m && token.size() >= 4 && token.size() <= 5 && std::isdigit(static_cast<unsigned char>(token[1]))) fail("Illegal search move " + token);
                    else if (!m) break;
                    else if (std::find(limits.searchMoves.begin(), limits.searchMoves.end(), m) == limits.searchMoves.end())
                        limits.searchMoves.push_back(m);
                    ++i;
                }
                continue;
            }
            std::int64_t v;
            if (i + 1 >= tokens.size() || !parse_number(tokens[i + 1], v)) { fail("Ignored go parameter " + name); continue; }
            ++i;
            v = std::clamp<std::int64_t>(v, 0, 1000000000000LL);
            if (name == "depth") { limits.depth = int(std::clamp<std::int64_t>(v, 1, MaxPly - 2)); fixedDepth = true; }
            else if (name == "nodes") limits.nodes = std::max<std::uint64_t>(1, std::uint64_t(v));
            else if (name == "movetime") moveTime = v;
            else if (name == "wtime") whiteTime = v;
            else if (name == "btime") blackTime = v;
            else if (name == "winc") whiteInc = v;
            else if (name == "binc") blackInc = v;
            else if (name == "movestogo") movesToGo = v;
            else if (name == "mate") { limits.depth = int(std::clamp<std::int64_t>(v * 2, 1, MaxPly - 2)); fixedDepth = true; }
            else if (name == "perft") { perft_command(board, int(std::min<std::int64_t>(v, 12))); return; }
            else fail("Ignored go parameter " + name);
        }
        if (moveTime >= 0) {
            limits.hardMs = std::max<std::int64_t>(1, moveTime - overhead);
        } else {
            auto available = board.turn == White ? whiteTime : blackTime;
            auto increment = board.turn == White ? whiteInc : blackInc;
            if (available >= 0 && !limits.infinite) {
                const int ply = int(std::min<std::int64_t>(120, 2LL * (board.fullmove - 1) + int(board.turn)));
                const std::int64_t remaining = movesToGo ? std::min<std::int64_t>(movesToGo, 50) : 40;
                const auto margin = std::max<std::int64_t>(overhead, 8);
                const auto usable = std::max<std::int64_t>(1, available - margin);
                const auto reserve = std::min(usable / 2, margin * (remaining - 1));
                const auto budget = usable - reserve + increment * (remaining - 1);
                const double share = movesToGo ? std::min(1.15, 0.86 + ply / 240.0) : 0.76 + 0.055 * std::sqrt(double(ply + 2));
                const auto target = std::int64_t(share * double(budget) / double(remaining));
                limits.softMs = std::clamp<std::int64_t>(target, 1, std::max<std::int64_t>(1, usable * 3 / 5));
                if (ponder) limits.softMs += limits.softMs / 4;
                const double most = movesToGo ? std::min(4.0, 1.3 + 0.11 * double(remaining)) : 5.0;
                // leave room for the next move even when the clock is nearly empty
                const auto cap = movesToGo == 1 ? usable : std::min(usable - reserve, std::max<std::int64_t>(1, usable * 4 / 5));
                limits.hardMs = std::min(cap, std::int64_t(double(limits.softMs) * most));
            }
        }
        if (!fixedDepth && !limits.nodes && !limits.hardMs) limits.infinite = true;
        waiting = limits.infinite || limits.ponder;
        control = std::make_shared<SearchControl>();
        control->pondering = limits.ponder;
        Board root = board;
        auto past = history;
        auto shared = control;
        searcher.start([this, root, past = std::move(past), limits, shared] { run_search(root, past, limits, *tt, *shared, &memory); });
    }

public:
    explicit Engine(std::string problem) : networkError(std::move(problem)) {}
    ~Engine() { finish(true); }

    void run() {
        if (!network_loaded()) fail(networkError + ", playing with the much weaker classical evaluation");
        std::string line;
        while (std::getline(std::cin, line)) {
            auto tokens = words(line);
            if (tokens.empty()) continue;
            const std::string& command = tokens[0];
            if (command == "uci") {
                identify();
            } else if (command == "isready") output("readyok");
            else if (command == "ucinewgame") { finish(true); tt->clear(); memory.clear(); }
            else if (command == "position") position(tokens);
            else if (command == "setoption") option(line, tokens);
            else if (command == "go") go(tokens);
            else if (command == "stop") finish(true);
            else if (command == "ponderhit") {
                if (control) {
                    control->pondering.store(false);
                    if (control->ripe.load()) control->stop.store(true, std::memory_order_relaxed);
                }
                waiting = false;
            }
            else if (command == "quit") { finish(true); return; }
            else if (command == "d") output("Fen: " + board.fen());
            else if (command == "eval") {
                output("info string Classical: " + std::to_string(to_centipawns(evaluate_classic(board))) + " cp");
                if (network_loaded()) output("info string NNUE: " + std::to_string(to_centipawns(network_evaluate(board))) + " cp (" + network_name() + ")");
                output("info string Evaluation: " + std::to_string(to_centipawns(evaluate(board))) + " cp");
            }
            else if (command == "perft") {
                int depth;
                if (tokens.size() != 2 || !parse_number(tokens[1], depth) || depth < 0 || depth > 12) fail("Invalid perft depth");
                else { finish(true); perft_command(board, depth); }
            } else if (command == "bench") {
                int depth = 9;
                if (tokens.size() > 1 && (!parse_number(tokens[1], depth) || depth < 1 || depth > 20)) fail("Invalid benchmark depth");
                else { finish(true); benchmark(depth); }
            } else if (command == "selftest") { finish(true); selftest(); }
            else fail("Unknown command " + command);
        }
        finish(waiting);
    }
};

}

void run_uci(const std::string& networkError) {
    Engine engine(networkError);
    engine.run();
}

}
