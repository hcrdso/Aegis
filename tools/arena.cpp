#include "../src/board.hpp"

#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <random>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <vector>

using namespace aegis;
using Clock = std::chrono::steady_clock;

namespace {

struct Player {
    std::string name = "engine", path;
    std::vector<std::pair<std::string,std::string>> options;
    std::int64_t nodes = 0, movetime = 0, base = 0, increment = 0, period = 0;
};

class Process {
    HANDLE process = nullptr, input = nullptr, output = nullptr, arrived = nullptr;
    std::string buffer;

public:
    explicit Process(const Player& player) {
        SECURITY_ATTRIBUTES attributes{sizeof(attributes),nullptr,TRUE};
        HANDLE childIn, childOut;
        static std::mutex lock;
        static int pipes = 0;
        std::scoped_lock guard(lock);
        // anonymous pipes cannot wait with a timeout, so the engine writes to a named one
        const std::string pipe = "\\\\.\\pipe\\arena-" + std::to_string(GetCurrentProcessId()) + "-" + std::to_string(pipes++);
        output = CreateNamedPipeA(pipe.c_str(),PIPE_ACCESS_INBOUND | FILE_FLAG_OVERLAPPED,PIPE_TYPE_BYTE | PIPE_WAIT,1,1 << 16,1 << 16,0,nullptr);
        childOut = CreateFileA(pipe.c_str(),GENERIC_WRITE,0,&attributes,OPEN_EXISTING,0,nullptr);
        arrived = CreateEventA(nullptr,TRUE,FALSE,nullptr);
        if (output == INVALID_HANDLE_VALUE || childOut == INVALID_HANDLE_VALUE || !arrived || !CreatePipe(&childIn,&input,&attributes,0)) throw std::runtime_error("Could not create pipes");
        SetHandleInformation(input,HANDLE_FLAG_INHERIT,0);
        STARTUPINFOA startup{};
        startup.cb = sizeof(startup);
        startup.dwFlags = STARTF_USESTDHANDLES;
        startup.hStdInput = childIn;
        startup.hStdOutput = childOut;
        startup.hStdError = childOut;
        PROCESS_INFORMATION info{};
        std::string command = "\"" + player.path + "\"";
        bool started = CreateProcessA(nullptr,command.data(),nullptr,nullptr,TRUE,CREATE_NO_WINDOW,nullptr,nullptr,&startup,&info);
        CloseHandle(childIn);
        CloseHandle(childOut);
        if (!started) throw std::runtime_error("Could not start " + player.path);
        CloseHandle(info.hThread);
        process = info.hProcess;
        send("uci");
        wait("uciok",30000);
        for (const auto& [name,value] : player.options) send("setoption name " + name + " value " + value);
        ready();
    }

    ~Process() {
        try { send("quit"); } catch (const std::exception&) {}
        if (WaitForSingleObject(process,2000) != WAIT_OBJECT_0) TerminateProcess(process,1);
        CloseHandle(process);
        CloseHandle(input);
        CloseHandle(output);
        CloseHandle(arrived);
    }

    Process(const Process&) = delete;
    Process& operator=(const Process&) = delete;

    void send(std::string line) {
        line += '\n';
        DWORD written;
        if (!WriteFile(input,line.data(),DWORD(line.size()),&written,nullptr)) throw std::runtime_error("Engine closed its input");
    }

    std::string read(std::int64_t timeout) {
        auto begin = Clock::now();
        while (true) {
            auto end = buffer.find('\n');
            if (end != std::string::npos) {
                std::string line = buffer.substr(0,end);
                buffer.erase(0,end + 1);
                if (!line.empty() && line.back() == '\r') line.pop_back();
                return line;
            }
            char chunk[8192];
            DWORD size = 0;
            OVERLAPPED pending{};
            pending.hEvent = arrived;
            if (!ReadFile(output,chunk,sizeof(chunk),nullptr,&pending)) {
                if (GetLastError() != ERROR_IO_PENDING) throw std::runtime_error("Engine terminated");
                const auto waited = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - begin).count();
                if (WaitForSingleObject(arrived,DWORD(std::max<std::int64_t>(0,timeout - waited))) != WAIT_OBJECT_0) {
                    CancelIo(output);
                    GetOverlappedResult(output,&pending,&size,TRUE);
                    throw std::runtime_error("Engine did not answer");
                }
            }
            if (!GetOverlappedResult(output,&pending,&size,FALSE)) throw std::runtime_error("Engine terminated");
            buffer.append(chunk,size);
        }
    }

    void wait(const std::string& expected, std::int64_t timeout) { while (read(timeout) != expected) {} }
    void ready() { send("isready"); wait("readyok",30000); }
};

struct Statistics {
    std::array<std::uint64_t,5> pairs{};
    std::array<std::uint64_t,3> games{};
    std::array<std::uint64_t,2> nodes{}, depth{}, moves{}, forfeits{};
    std::array<double,2> seconds{};
};

struct Options {
    std::array<Player,2> players;
    int concurrency = 8, pairs = 500, maxPlies = 400;
    std::uint64_t seed = 1;
    double elo0 = 0, elo1 = 0;
    bool adjudicate = true;
    std::string pgn, json;
    std::vector<std::string> book;
};

std::vector<std::string> split(const std::string& line) {
    std::istringstream stream(line);
    std::vector<std::string> result;
    std::string word;
    while (stream >> word) result.push_back(word);
    return result;
}

std::string san(const Board& board, Move move) {
    if (flag_of(move) == Castle) return to_sq(move) > from_sq(move) ? "O-O" : "O-O-O";
    int p = type_of(board.squares[from_sq(move)]);
    std::string text;
    if (p == Pawn) { if (board.tactical(move) && board.victim(move) != Empty) text += char('a' + file_of(from_sq(move))); }
    else {
        text += "PNBRQK"[p];
        MoveList list;
        board.generate(list);
        bool ambiguous = false, sameFile = false, sameRank = false;
        for (Move other : list) if (other != move && to_sq(other) == to_sq(move) && board.squares[from_sq(other)] == board.squares[from_sq(move)]) {
            Board next = board;
            if (!next.make(other)) continue;
            ambiguous = true;
            sameFile |= file_of(from_sq(other)) == file_of(from_sq(move));
            sameRank |= rank_of(from_sq(other)) == rank_of(from_sq(move));
        }
        if (ambiguous) {
            if (!sameFile || sameRank) text += char('a' + file_of(from_sq(move)));
            if (sameFile) text += char('1' + rank_of(from_sq(move)));
        }
    }
    if (board.victim(move) != Empty) text += 'x';
    text += square_name(to_sq(move));
    if (promotion(move)) { text += '='; text += "NBRQ"[promotion_type(move) - Knight]; }
    return text;
}

struct Outcome { double white = 0.5; std::string reason, moves; };

struct Side { std::uint64_t nodes = 0, depth = 0, moves = 0, forfeits = 0; double seconds = 0; };

Outcome play(const std::string& fen, std::array<Process*,2> engines, std::array<const Player*,2> players, std::array<Side,2>& sides, const Options& options) {
    Outcome outcome;
    Board board;
    std::string error;
    if (!Board::from_fen(fen,board,error)) throw std::runtime_error("Invalid opening " + fen);
    for (auto* engine : engines) { engine->send("ucinewgame"); engine->ready(); }
    std::vector<std::uint64_t> history{board.key};
    std::array<double,2> clock = {double(players[0]->base),double(players[1]->base)};
    std::array<std::int64_t,2> made{};
    std::string command = "position fen " + fen;
    bool first = true;
    int winning = 0, losing = 0, level = 0;
    std::ostringstream text;
    for (int ply = 0; ply < options.maxPlies; ++ply) {
        if (!board.has_legal_move()) {
            outcome.reason = board.in_check() ? "checkmate" : "stalemate";
            if (board.in_check()) outcome.white = board.turn == White ? 0 : 1;
            break;
        }
        if (board.insufficient()) { outcome.reason = "insufficient material"; break; }
        if (board.halfmove >= 100) { outcome.reason = "fifty moves"; break; }
        if (std::count(history.begin(),history.end(),board.key) >= 3) { outcome.reason = "threefold repetition"; break; }
        int turn = board.turn;
        const Player& player = *players[turn];
        Process& engine = *engines[turn];
        engine.send(command);
        std::ostringstream go;
        go << "go";
        if (player.nodes) go << " nodes " << player.nodes;
        else if (player.movetime) go << " movetime " << player.movetime;
        else go << " wtime " << std::max(1,int(clock[0])) << " btime " << std::max(1,int(clock[1])) << " winc " << players[0]->increment << " binc " << players[1]->increment;
        if (player.base && player.period) go << " movestogo " << player.period - made[turn] % player.period;
        auto begin = Clock::now();
        engine.send(go.str());
        std::string best;
        std::uint64_t nodes = 0;
        int depth = 0, score = 0;
        while (true) {
            auto tokens = split(engine.read(120000));
            if (tokens.empty()) continue;
            if (tokens[0] == "bestmove") { best = tokens.size() > 1 ? tokens[1] : ""; break; }
            if (tokens[0] != "info") continue;
            for (std::size_t i = 1; i + 1 < tokens.size(); ++i) {
                if (tokens[i] == "string") break;
                if (tokens[i] == "nodes") nodes = std::stoull(tokens[i + 1]);
                if (tokens[i] == "depth") depth = std::stoi(tokens[i + 1]);
                if (tokens[i] == "cp") score = std::stoi(tokens[i + 1]);
                if (tokens[i] == "mate") score = std::stoi(tokens[i + 1]) > 0 ? 30000 : -30000;
                if (tokens[i] == "pv") break;
            }
        }
        double spent = std::chrono::duration<double>(Clock::now() - begin).count();
        sides[turn].seconds += spent;
        sides[turn].nodes += nodes;
        sides[turn].depth += depth;
        ++sides[turn].moves;
        if (player.base) {
            clock[turn] -= spent * 1000;
            if (clock[turn] < -20) { ++sides[turn].forfeits; outcome.white = turn == White ? 0 : 1; outcome.reason = "time forfeit"; break; }
            clock[turn] = std::max(clock[turn],0.0) + double(player.increment);
            if (++made[turn]; player.period && made[turn] % player.period == 0) clock[turn] += double(player.base);
        }
        Move move = board.parse_move(best);
        if (!move) throw std::runtime_error(player.name + " played illegal move '" + best + "' in " + board.fen());
        if (board.turn == White) text << board.fullmove << ". ";
        text << san(board,move) << ' ';
        int white = turn == White ? score : -score;
        winning = white > 1000 ? winning + 1 : 0;
        losing = white < -1000 ? losing + 1 : 0;
        level = std::abs(score) <= 8 && ply >= 80 ? level + 1 : 0;
        board.make(move);
        history.push_back(board.key);
        if (board.halfmove == 0) level = 0;
        command += first ? " moves " + best : " " + best;
        first = false;
        if (options.adjudicate) {
            if (winning >= 8) { outcome.white = 1; outcome.reason = "adjudication"; break; }
            if (losing >= 8) { outcome.white = 0; outcome.reason = "adjudication"; break; }
            if (level >= 16) { outcome.reason = "adjudication"; break; }
        }
    }
    if (outcome.reason.empty()) outcome.reason = "ply limit";
    outcome.moves = text.str();
    return outcome;
}

double expected(double elo) { return 1 / (1 + std::pow(10,-elo / 400)); }
double elo_of(double score) { score = std::clamp(score,1e-6,1 - 1e-6); return -400 * std::log10(1 / score - 1); }

struct Estimate { double score, elo, margin, llr, los; };

Estimate estimate(const Statistics& s, const Options& options) {
    double n = 0, mean = 0, variance = 0;
    for (int i = 0; i < 5; ++i) { n += double(s.pairs[i]); mean += double(s.pairs[i]) * i / 4; }
    if (n < 1) return {0.5,0,0,0,0.5};
    mean /= n;
    for (int i = 0; i < 5; ++i) variance += double(s.pairs[i]) * (i / 4.0 - mean) * (i / 4.0 - mean);
    variance = std::max(variance / n,1e-6);
    double error = std::sqrt(variance / n);
    double s0 = expected(options.elo0), s1 = expected(options.elo1);
    return {mean,elo_of(mean),(elo_of(mean + 1.96 * error) - elo_of(mean - 1.96 * error)) / 2,
        n * (s1 - s0) * (2 * mean - s0 - s1) / (2 * variance),0.5 * (1 + std::erf((mean - 0.5) / error / std::sqrt(2.0)))};
}

void assign(Player& player, const std::string& name, const std::string& value) {
    if (name == "name") player.name = value;
    else if (name == "path") player.path = value;
    else if (name == "nodes") player.nodes = std::stoll(value);
    else if (name == "movetime") player.movetime = std::stoll(value);
    else if (name == "tc") {
        const auto slash = value.find('/'), plus = value.find('+'), start = slash == std::string::npos ? 0 : slash + 1;
        if (start) player.period = std::stoll(value.substr(0,slash));
        player.base = std::int64_t(std::stod(value.substr(start,plus == std::string::npos ? plus : plus - start)) * 1000);
        player.increment = plus == std::string::npos ? 0 : std::int64_t(std::stod(value.substr(plus + 1)) * 1000);
    } else if (name == "option") {
        auto equal = value.find('=');
        player.options.emplace_back(value.substr(0,equal),value.substr(equal + 1));
    } else throw std::runtime_error("Unknown engine setting " + name);
}

struct Parameter { std::string name; double value, start, minimum, maximum, step; };

int tune(Options options, int iterations, const std::string& path) {
    std::vector<Parameter> parameters;
    {
        Process engine(options.players[0]);
        engine.send("uci");
        while (true) {
            auto tokens = split(engine.read(30000));
            if (!tokens.empty() && tokens[0] == "uciok") break;
            if (tokens.size() == 11 && tokens[1] == "name" && tokens[4] == "spin" && std::string("HashThreadsMultiPV").find(tokens[2]) == std::string::npos) {
                double value = std::stod(tokens[6]), minimum = std::stod(tokens[8]), maximum = std::stod(tokens[10]);
                parameters.push_back({tokens[2],value,value,minimum,maximum,(maximum - minimum) / 14});
            }
        }
    }
    if (parameters.empty()) throw std::runtime_error("The engine was not built with tunable parameters");
    std::ifstream saved(path);
    for (std::string name; saved >> name;) {
        double value;
        saved >> value;
        for (auto& p : parameters) if (p.name == name) p.value = value;
    }
    std::cout << "Tuning " << parameters.size() << " parameters over " << iterations << " pairs\n" << std::flush;
    std::mutex lock;
    std::atomic<int> next{0};
    std::string failure;
    double total = 0;
    auto save = [&] {
        std::ofstream file(path);
        for (const auto& p : parameters) file << p.name << ' ' << p.value << '\n';
    };
    auto begin = Clock::now();
    std::vector<std::thread> workers;
    for (int job = 0; job < options.concurrency; ++job) workers.emplace_back([&, job] {
        try {
            std::mt19937_64 random(options.seed * 977 + std::uint64_t(job));
            Process a(options.players[0]), b(options.players[0]);
            while (failure.empty()) {
                int iteration = next.fetch_add(1);
                if (iteration >= iterations) return;
                double decay = std::pow(1.0 + iteration,-0.101), gain = std::pow((1.0 + 0.1 * iterations) / (1.0 + iteration + 0.1 * iterations),0.602);
                std::vector<int> direction(parameters.size());
                {
                    std::scoped_lock guard(lock);
                    for (std::size_t i = 0; i < parameters.size(); ++i) {
                        const auto& p = parameters[i];
                        direction[i] = random() & 1 ? 1 : -1;
                        double shift = p.step * decay / std::pow(double(iterations),-0.101) * direction[i];
                        a.send("setoption name " + p.name + " value " + std::to_string(int(std::lround(std::clamp(p.value + shift,p.minimum,p.maximum)))));
                        b.send("setoption name " + p.name + " value " + std::to_string(int(std::lround(std::clamp(p.value - shift,p.minimum,p.maximum)))));
                    }
                }
                std::array<Side,2> sides;
                const std::string& fen = options.book[std::size_t(iteration) % options.book.size()];
                Outcome first = play(fen,{&a,&b},{&options.players[0],&options.players[0]},sides,options);
                Outcome second = play(fen,{&b,&a},{&options.players[0],&options.players[0]},sides,options);
                double result = first.white - second.white;
                std::scoped_lock guard(lock);
                total += std::abs(result);
                for (std::size_t i = 0; i < parameters.size(); ++i) {
                    auto& p = parameters[i];
                    p.value = std::clamp(p.value + 0.055 * gain * p.step * result * direction[i],p.minimum,p.maximum);
                }
                if ((iteration + 1) % 200 == 0) {
                    save();
                    std::cout << iteration + 1 << " pairs, " << int(std::chrono::duration<double>(Clock::now() - begin).count()) << " s, decisive " << total / (iteration + 1) << std::endl;
                }
            }
        } catch (const std::exception& error) {
            std::scoped_lock guard(lock);
            failure = error.what();
        }
    });
    for (auto& worker : workers) worker.join();
    save();
    for (const auto& p : parameters) std::cout << p.name << ' ' << p.start << " -> " << std::round(p.value) << '\n';
    if (!failure.empty()) throw std::runtime_error(failure);
    return 0;
}

int write_book(const std::string& path, int size, std::uint64_t seed) {
    std::mt19937_64 random(seed);
    std::ofstream file(path);
    std::map<std::uint64_t,bool> seen;
    for (int written = 0; written < size;) {
        Board board;
        std::string error;
        Board::from_fen(StartFen,board,error);
        int plies = 8 + int(random() % 2);
        bool valid = true;
        for (int i = 0; i < plies && valid; ++i) {
            MoveList moves, legal;
            board.generate(moves);
            for (Move m : moves) { Board next = board; if (next.make(m)) legal.add(m); }
            if (!legal.size) valid = false;
            else board.make(legal.moves[random() % std::uint64_t(legal.size)]);
        }
        if (!valid || board.in_check() || !board.has_legal_move() || std::abs(evaluate_classic(board)) > 90 || !seen.emplace(board.key,true).second) continue;
        file << board.fen() << '\n';
        ++written;
    }
    return file ? 0 : 1;
}

}

int main(int argc, char** argv) try {
    init_endgames();
    if (argc == 5 && std::string_view(argv[1]) == "book") return write_book(argv[2],std::stoi(argv[3]),std::stoull(argv[4]));
    Options options;
    std::string bookPath, tuningPath;
    int iterations = 0;
    int target = -1;
    for (int i = 1; i < argc; ++i) {
        std::string token = argv[i];
        if (token == "-a" || token == "-b") { target = token == "-b"; continue; }
        if (token == "-each") { target = 2; continue; }
        if (token.starts_with("-")) {
            if (++i >= argc) throw std::runtime_error("Missing value for " + token);
            std::string value = argv[i];
            if (token == "-book") bookPath = value;
            else if (token == "-pairs") options.pairs = std::stoi(value);
            else if (token == "-jobs") options.concurrency = std::stoi(value);
            else if (token == "-seed") options.seed = std::stoull(value);
            else if (token == "-pgn") options.pgn = value;
            else if (token == "-json") options.json = value;
            else if (token == "-tune") tuningPath = value;
            else if (token == "-iterations") iterations = std::stoi(value);
            else if (token == "-adjudicate") options.adjudicate = value == "on";
            else if (token == "-sprt") { auto comma = value.find(','); options.elo0 = std::stod(value.substr(0,comma)); options.elo1 = std::stod(value.substr(comma + 1)); }
            else throw std::runtime_error("Unknown option " + token);
            target = -1;
            continue;
        }
        auto equal = token.find('=');
        if (target < 0 || equal == std::string::npos) throw std::runtime_error("Unexpected argument " + token);
        for (int p = 0; p < 2; ++p) if (target == 2 || target == p) assign(options.players[p],token.substr(0,equal),token.substr(equal + 1));
    }
    std::ifstream book(bookPath);
    for (std::string line; std::getline(book,line);) if (!line.empty()) options.book.push_back(line);
    if (options.book.empty()) throw std::runtime_error("The opening book is empty");
    std::shuffle(options.book.begin(),options.book.end(),std::mt19937_64(options.seed));
    options.pairs = std::min(options.pairs,int(options.book.size()));
    if (!tuningPath.empty()) return tune(options,iterations,tuningPath);
    Statistics total;
    std::mutex lock;
    std::atomic<int> next{0};
    std::atomic<bool> stop{false};
    std::string failure;
    std::ofstream pgn;
    if (!options.pgn.empty()) pgn.open(options.pgn);
    auto begin = Clock::now();
    auto report = [&](const char* prefix) {
        Estimate e = estimate(total,options);
        auto games = total.games[0] + total.games[1] + total.games[2];
        std::cout << prefix << games << " games  +" << total.games[2] << " =" << total.games[1] << " -" << total.games[0] << "  score " << std::round(e.score * 1000) / 10
                  << "%  elo " << std::round(e.elo * 10) / 10 << " +/- " << std::round(e.margin * 10) / 10 << "  LOS " << std::round(e.los * 1000) / 10 << "%";
        if (options.elo1 != options.elo0) std::cout << "  LLR " << std::round(e.llr * 100) / 100;
        std::cout << "  pairs [" << total.pairs[0] << ' ' << total.pairs[1] << ' ' << total.pairs[2] << ' ' << total.pairs[3] << ' ' << total.pairs[4] << "]" << std::endl;
    };
    std::vector<std::thread> workers;
    for (int job = 0; job < options.concurrency; ++job) workers.emplace_back([&] {
        try {
            Process a(options.players[0]), b(options.players[1]);
            while (!stop.load()) {
                int index = next.fetch_add(1);
                if (index >= options.pairs) return;
                const std::string& fen = options.book[index];
                std::array<Side,2> sides;
                std::array<Side,2> reversed;
                Outcome first = play(fen,{&a,&b},{&options.players[0],&options.players[1]},sides,options);
                Outcome second = play(fen,{&b,&a},{&options.players[1],&options.players[0]},reversed,options);
                std::scoped_lock guard(lock);
                double scoreA = first.white, scoreB = 1 - second.white;
                ++total.pairs[int(std::lround((scoreA + scoreB) * 2))];
                ++total.games[int(scoreA * 2)];
                ++total.games[int(scoreB * 2)];
                for (int p = 0; p < 2; ++p) for (const Side& side : {sides[p],reversed[1 - p]}) {
                    total.nodes[p] += side.nodes; total.depth[p] += side.depth; total.moves[p] += side.moves; total.forfeits[p] += side.forfeits; total.seconds[p] += side.seconds;
                }
                if (pgn) for (int game = 0; game < 2; ++game) {
                    const Outcome& o = game ? second : first;
                    std::string result = o.white == 1 ? "1-0" : o.white == 0 ? "0-1" : "1/2-1/2";
                    pgn << "[Event \"Aegis arena\"]\n[Round \"" << index + 1 << '.' << game + 1 << "\"]\n[White \"" << options.players[game].name << "\"]\n[Black \"" << options.players[1 - game].name
                        << "\"]\n[Result \"" << result << "\"]\n[SetUp \"1\"]\n[FEN \"" << fen << "\"]\n[Termination \"" << o.reason << "\"]\n\n" << o.moves << result << "\n\n";
                }
                auto played = total.games[0] + total.games[1] + total.games[2];
                if (played % 100 == 0) report("");
                if (options.elo1 != options.elo0 && played >= 100) {
                    double llr = estimate(total,options).llr;
                    if (llr >= 2.94 || llr <= -2.94) stop = true;
                }
            }
        } catch (const std::exception& error) {
            std::scoped_lock guard(lock);
            if (failure.empty()) failure = error.what();
            stop = true;
        }
    });
    for (auto& worker : workers) worker.join();
    report("Final: ");
    double elapsed = std::chrono::duration<double>(Clock::now() - begin).count();
    for (int p = 0; p < 2; ++p) std::cout << options.players[p].name << ": depth " << std::round(10.0 * double(total.depth[p]) / double(std::max<std::uint64_t>(1,total.moves[p]))) / 10
        << ", " << int(double(total.nodes[p]) / std::max(total.seconds[p],1e-9) / 1000) << " knps, " << std::round(10000.0 * total.seconds[p] / double(std::max<std::uint64_t>(1,total.moves[p]))) / 10 << " ms per move, time losses " << total.forfeits[p] << '\n';
    std::cout << "Elapsed " << int(elapsed) << " s\n";
    if (!options.json.empty()) {
        Estimate e = estimate(total,options);
        std::ofstream file(options.json);
        file << "{\n  \"candidate\": \"" << options.players[0].name << "\",\n  \"opponent\": \"" << options.players[1].name << "\",\n  \"wins\": " << total.games[2] << ",\n  \"draws\": " << total.games[1]
             << ",\n  \"losses\": " << total.games[0] << ",\n  \"score\": " << e.score << ",\n  \"elo\": " << e.elo << ",\n  \"elo_margin_95\": " << e.margin << ",\n  \"pentanomial\": [" << total.pairs[0] << ", "
             << total.pairs[1] << ", " << total.pairs[2] << ", " << total.pairs[3] << ", " << total.pairs[4] << "],\n  \"movetime_ms\": " << options.players[0].movetime << ",\n  \"moves_per_period\": " << options.players[0].period << ",\n  \"base_ms\": " << options.players[0].base
             << ",\n  \"increment_ms\": " << options.players[0].increment << ",\n  \"nodes_per_move\": " << options.players[0].nodes << ",\n  \"time_losses\": [" << total.forfeits[0] << ", " << total.forfeits[1]
             << "],\n  \"average_depth\": [" << double(total.depth[0]) / double(std::max<std::uint64_t>(1,total.moves[0])) << ", " << double(total.depth[1]) / double(std::max<std::uint64_t>(1,total.moves[1]))
             << "],\n  \"average_ms\": [" << 1000.0 * total.seconds[0] / double(std::max<std::uint64_t>(1,total.moves[0])) << ", " << 1000.0 * total.seconds[1] / double(std::max<std::uint64_t>(1,total.moves[1]))
             << "],\n  \"seconds\": " << elapsed << "\n}\n";
    }
    if (!failure.empty()) { std::cerr << "Error: " << failure << '\n'; return 1; }
    return 0;
} catch (const std::exception& error) {
    std::cerr << "Error: " << error.what() << '\n';
    return 1;
}
