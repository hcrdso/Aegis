#include "version.hpp"
#include "nnue.hpp"
#include "piece_art.hpp"
#include "search.hpp"

#include <windows.h>
#include <windowsx.h>
#include <mmsystem.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <mutex>
#include <optional>
#include <sstream>
#include <thread>

namespace aegis {

namespace {

constexpr COLORREF Background = RGB(43, 42, 40);
constexpr COLORREF Panel = RGB(52, 51, 48);
constexpr COLORREF Border = RGB(74, 72, 67);
constexpr COLORREF Text = RGB(233, 230, 224);
constexpr COLORREF Muted = RGB(166, 161, 152);
constexpr COLORREF Accent = RGB(224, 182, 128);
constexpr COLORREF LightSquare = RGB(237, 214, 176);
constexpr COLORREF DarkSquare = RGB(184, 135, 98);
constexpr COLORREF MoveLight = RGB(240, 216, 130);
constexpr COLORREF MoveDark = RGB(207, 166, 89);
constexpr COLORREF WhiteSide = RGB(238, 235, 228);
constexpr COLORREF BlackSide = RGB(24, 23, 22);
constexpr UINT SearchDone = WM_APP + 1;
constexpr UINT SearchProgress = WM_APP + 2;
constexpr int MoveSound = 201;
constexpr int CaptureSound = 202;

std::wstring wide(std::string_view value) { return {value.begin(), value.end()}; }

void fill(HDC dc, RECT rect, COLORREF color) {
    HBRUSH brush = CreateSolidBrush(color);
    FillRect(dc, &rect, brush);
    DeleteObject(brush);
}

void rounded(HDC dc, RECT r, COLORREF color, COLORREF stroke, int radius = 4) {
    HBRUSH brush = CreateSolidBrush(color);
    HPEN pen = CreatePen(PS_SOLID, 1, stroke);
    auto oldBrush = SelectObject(dc, brush);
    auto oldPen = SelectObject(dc, pen);
    RoundRect(dc, r.left, r.top, r.right, r.bottom, radius, radius);
    SelectObject(dc, oldBrush);
    SelectObject(dc, oldPen);
    DeleteObject(brush);
    DeleteObject(pen);
}

void text(HDC dc, std::wstring_view value, RECT r, int size, COLORREF color = Text, int weight = FW_NORMAL, UINT align = DT_LEFT | DT_SINGLELINE | DT_VCENTER, const wchar_t* face = L"Segoe UI") {
    HFONT font = CreateFontW(-size, 0, 0, 0, weight, FALSE, FALSE, FALSE, DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY, DEFAULT_PITCH, face);
    auto old = SelectObject(dc, font);
    SetBkMode(dc, TRANSPARENT);
    SetTextColor(dc, color);
    DrawTextW(dc, value.data(), int(value.size()), &r, align | DT_NOPREFIX);
    SelectObject(dc, old);
    DeleteObject(font);
}

void circle(HDC dc, int x, int y, int radius, COLORREF color, bool ring = false) {
    HPEN pen = CreatePen(PS_SOLID, ring ? 4 : 1, color);
    HBRUSH brush = ring ? static_cast<HBRUSH>(GetStockObject(NULL_BRUSH)) : CreateSolidBrush(color);
    auto oldPen = SelectObject(dc, pen);
    auto oldBrush = SelectObject(dc, brush);
    Ellipse(dc, x-radius, y-radius, x+radius, y+radius);
    SelectObject(dc, oldPen);
    SelectObject(dc, oldBrush);
    DeleteObject(pen);
    if (!ring) DeleteObject(brush);
}

void arrow(HDC dc, POINT from, POINT to, int cell) {
    const float dx = float(to.x - from.x), dy = float(to.y - from.y), length = std::hypot(dx,dy);
    if (length < 1) return;
    const float ux = dx / length, uy = dy / length, half = float(cell) * 0.09f, head = float(cell) * 0.36f, wing = float(cell) * 0.25f, start = float(cell) * 0.18f;
    auto at = [&](float along, float aside) { return Gdiplus::PointF(float(from.x) + ux * along - uy * aside, float(from.y) + uy * along + ux * aside); };
    const std::array<Gdiplus::PointF, 7> shape = {at(start,half),at(length - head,half),at(length - head,wing),at(length,0),at(length - head,-wing),at(length - head,-half),at(start,-half)};
    Gdiplus::Graphics graphics(dc);
    graphics.SetSmoothingMode(Gdiplus::SmoothingModeAntiAlias);
    Gdiplus::SolidBrush brush(Gdiplus::Color(200,62,116,92));
    graphics.FillPolygon(&brush,shape.data(),int(shape.size()));
}

std::string san(const Board& board, Move move, const Board& next) {
    int from = from_sq(move), to = to_sq(move);
    PieceType type = type_of(board.squares[from]);
    std::string name;
    if (flag_of(move) == Castle) name = to > from ? "O-O" : "O-O-O";
    else {
        bool capture = board.victim(move) != Empty;
        if (type != Pawn) {
            name += "PNBRQK"[type];
            MoveList list;
            board.generate(list);
            bool other = false, sameFile = false, sameRank = false;
            for (Move m : list) if (m != move && to_sq(m) == to && board.squares[from_sq(m)] == board.squares[from]) {
                Board candidate = board;
                if (!candidate.make(m)) continue;
                other = true;
                sameFile |= file_of(from_sq(m)) == file_of(from);
                sameRank |= rank_of(from_sq(m)) == rank_of(from);
            }
            if (other) {
                if (!sameFile || sameRank) name += char('a' + file_of(from));
                if (sameFile) name += char('1' + rank_of(from));
            }
        } else if (capture) name += char('a' + file_of(from));
        if (capture) name += 'x';
        name += square_name(to);
        if (promotion(move)) { name += '='; name += "PNBRQK"[promotion_type(move)]; }
    }
    if (next.in_check()) name += next.has_legal_move() ? '+' : '#';
    return name;
}

constexpr std::array<const wchar_t*, MaxLevel> LevelNames = {L"Level 1", L"Level 2", L"Level 3", L"Level 4", L"Level 5", L"Level 6", L"Level 7", L"Full strength"};

class App {
    HWND window = nullptr;
    PieceArt artwork;
    Board board;
    std::vector<Board> positions;
    std::vector<std::uint64_t> keys;
    std::vector<Move> moves;
    std::vector<std::string> notation;
    Color player = White;
    bool flipped = false, thinking = false, analysing = false;
    int selected = NoSquare, down = NoSquare, timeIndex = 1, level = MaxLevel;
    MoveList legal;
    std::wstring status = L"Your turn";
    std::wstring evaluation = L"Ready";
    double whiteShare = 0.5;
    SearchResult latest;
    TranspositionTable tt{128};
    SearchMemory memory;
    std::shared_ptr<SearchControl> control;
    Runner worker;
    std::mutex resultMutex;
    std::optional<SearchResult> result, partial;
    int bx = 32, by = 104, cell = 72, panelX = 640, panelWidth = 300;
    std::array<RECT, 8> buttons{};
    static constexpr std::array<int, 7> times = {300, 1000, 2000, 5000, 10000, 30000, 60000};
    static constexpr int AnalysisTime = 120000, LevelTime = 10000;

    std::wstring terminal() const {
        if (!board.has_legal_move()) {
            if (!board.in_check()) return L"Draw by stalemate";
            if (analysing) return board.turn == White ? L"Checkmate, Black wins" : L"Checkmate, White wins";
            return board.turn == player ? L"Checkmate, Aegis wins" : L"Checkmate, you win";
        }
        if (board.insufficient()) return L"Draw, not enough pieces to mate";
        if (board.halfmove >= 100) return L"Draw by the fifty-move rule";
        if (std::count(keys.begin(), keys.end(), board.key) >= 3) return L"Draw by threefold repetition";
        return {};
    }

    void stop_search() {
        if (control) control->stop.store(true, std::memory_order_relaxed);
        worker.wait();
        { std::scoped_lock lock(resultMutex); result.reset(); partial.reset(); }
        thinking = false;
    }

    void redraw() { if (window) InvalidateRect(window, nullptr, FALSE); }

    void new_game(Color color) {
        stop_search();
        std::string error;
        Board::from_fen(StartFen, board, error);
        player = color;
        flipped = color == Black;
        positions = {board};
        keys = {board.key};
        moves.clear();
        notation.clear();
        latest = {};
        evaluation = L"Ready";
        selected = down = NoSquare;
        tt.clear();
        memory.clear();
        advance();
    }

    void advance() {
        selected = NoSquare;
        legal.size = 0;
        auto end = terminal();
        if (!end.empty()) {
            status = end;
            if (analysing) {
                const bool mate = !board.has_legal_move() && board.in_check();
                evaluation = !mate ? L"\u00bd-\u00bd" : board.turn == White ? L"0-1" : L"1-0";
                whiteShare = !mate ? 0.5 : board.turn == White ? 0 : 1;
            }
        } else if (analysing) {
            status = board.turn == White ? L"White to move" : L"Black to move";
            start_search();
        } else if (board.turn == player) status = board.in_check() ? L"Your turn, check" : L"Your turn";
        else start_search();
        redraw();
    }

    void start_search() {
        if (thinking) return;
        thinking = true;
        if (!analysing) status = L"Aegis is thinking...";
        control = std::make_shared<SearchControl>();
        auto shared = control;
        Board root = board;
        auto history = keys;
        SearchLimits limits;
        limits.hardMs = analysing ? AnalysisTime : level < MaxLevel ? LevelTime : times[timeIndex];
        if (analysing) limits.progress = [this](const SearchResult& found) {
            { std::scoped_lock lock(resultMutex); partial = found; }
            PostMessageW(window, SearchProgress, 0, 0);
        };
        else limits.level = level;
        MoveList replies;
        board.generate(replies);
        if (!analysing && std::count_if(replies.begin(), replies.end(), [&](Move m) { return board.legal(m); }) == 1) limits.depth = 8;
        limits.threads = std::clamp(int(std::thread::hardware_concurrency()) / 2, 1, 8);
        limits.silent = true;
        worker.start([this, root, history = std::move(history), limits, shared] {
            auto searched = run_search(root, history, limits, tt, *shared, &memory);
            // the lower levels answer at once, which looks odd and cuts the sound of your own move
            while (limits.level < MaxLevel && std::chrono::steady_clock::now() - shared->start < std::chrono::milliseconds(500) && !shared->stop.load()) std::this_thread::sleep_for(std::chrono::milliseconds(10));
            { std::scoped_lock lock(resultMutex); result = std::move(searched); }
            PostMessageW(window, SearchDone, 0, 0);
        });
    }

    bool apply(Move m) {
        const bool capture = board.victim(m) != Empty;
        Board next = board;
        if (!next.make(m)) return false;
        if (analysing) { stop_search(); latest = {}; }
        PlaySoundW(MAKEINTRESOURCEW(capture ? CaptureSound : MoveSound), GetModuleHandleW(nullptr), SND_ASYNC | SND_RESOURCE | SND_NODEFAULT);
        notation.push_back(san(board, m, next));
        moves.push_back(m);
        board = next;
        positions.push_back(board);
        keys.push_back(board.key);
        advance();
        return true;
    }

    // the score of the last search as the panel shows it: from White's side while analysing, from yours in a game
    int shown_score() const { return analysing && board.turn == White ? latest.score : -latest.score; }

    void show(const SearchResult& found) {
        latest = found;
        const int score = shown_score();
        std::wostringstream line;
        if (std::abs(score) >= MateThreshold) line << L"M" << (score < 0 ? L"-" : L"") << (MateScore - std::abs(score) + 1) / 2;
        else line << std::showpos << std::fixed << std::setprecision(2) << to_centipawns(score) / 100.0;
        evaluation = line.str();
        whiteShare = std::abs(score) >= MateThreshold ? double(score > 0) : 1 / (1 + std::exp(-to_centipawns(score) / 200.0));
    }

    void progressed() {
        std::optional<SearchResult> value;
        { std::scoped_lock lock(resultMutex); value = std::move(partial); partial.reset(); }
        if (!value || !analysing) return;
        show(*value);
        redraw();
    }

    void analyse(bool on) {
        stop_search();
        analysing = on;
        latest = {};
        evaluation = L"Ready";
        advance();
    }

    void completed() {
        std::optional<SearchResult> value;
        { std::scoped_lock lock(resultMutex); value = std::move(result); result.reset(); }
        if (!value || !thinking) return;
        worker.wait();
        thinking = false;
        show(*value);
        if (analysing) { redraw(); return; }
        if (latest.move && board.turn != player) apply(latest.move);
        else advance();
    }

    void undo() {
        stop_search();
        if (moves.empty()) { advance(); return; }
        do {
            moves.pop_back(); notation.pop_back(); positions.pop_back(); keys.pop_back();
            board = positions.back();
        } while (!analysing && !moves.empty() && board.turn != player);
        latest = {};
        evaluation = L"Ready";
        advance();
    }

    void choose(int square) {
        if (square == NoSquare || (!analysing && (thinking || board.turn != player)) || !terminal().empty()) return;
        if (selected != NoSquare) {
            std::vector<Move> candidates;
            for (Move m : legal) if (to_sq(m) == square) candidates.push_back(m);
            if (!candidates.empty()) {
                Move chosen = candidates.front();
                if (candidates.size() > 1) {
                    HMENU menu = CreatePopupMenu();
                    AppendMenuW(menu, MF_STRING, 1, L"Promote to Queen");
                    AppendMenuW(menu, MF_STRING, 2, L"Promote to Rook");
                    AppendMenuW(menu, MF_STRING, 3, L"Promote to Bishop");
                    AppendMenuW(menu, MF_STRING, 4, L"Promote to Knight");
                    POINT point{}; GetCursorPos(&point);
                    int choice = int(TrackPopupMenu(menu, TPM_RETURNCMD | TPM_NONOTIFY, point.x, point.y, 0, window, nullptr));
                    DestroyMenu(menu);
                    if (!choice) { redraw(); return; }
                    PieceType target = PieceType(int(Queen) - (choice - 1));
                    for (Move m : candidates) if (promotion_type(m) == target) chosen = m;
                }
                apply(chosen);
                return;
            }
        }
        legal.size = 0;
        selected = NoSquare;
        if (board.squares[square] != Empty && color_of(board.squares[square]) == board.turn) {
            selected = square;
            MoveList list;
            board.generate(list);
            for (Move m : list) if (from_sq(m) == square) {
                Board child = board;
                if (child.make(m)) legal.add(m);
            }
        }
        redraw();
    }

    RECT square_rect(int square) const {
        int f = file_of(square), rank = rank_of(square);
        int column = flipped ? 7-f : f, row = flipped ? rank : 7-rank;
        return {bx+column*cell, by+row*cell, bx+(column+1)*cell, by+(row+1)*cell};
    }

    int square_at(int x, int y) const {
        if (x < bx || y < by || x >= bx+8*cell || y >= by+8*cell) return NoSquare;
        int f = (x-bx)/cell, row = (y-by)/cell;
        return flipped ? row*8 + 7-f : (7-row)*8 + f;
    }

    void draw_piece(HDC dc, int p, RECT r) {
        if (artwork.draw(dc,p,r)) return;
        constexpr std::array<wchar_t,6> glyph = {L'\x265f',L'\x265e',L'\x265d',L'\x265c',L'\x265b',L'\x265a'};
        std::wstring symbol(1,glyph[type_of(p)]);
        bool white = color_of(p) == White;
        int size = cell*78/100;
        RECT shadow = r; OffsetRect(&shadow, 1, 2);
        if (white) {
            for (int dx = -1; dx <= 1; ++dx) for (int dy = -1; dy <= 1; ++dy) {
                RECT outline = r; OffsetRect(&outline,dx,dy);
                text(dc,symbol,outline,size,RGB(34,44,53),FW_NORMAL,DT_CENTER|DT_SINGLELINE|DT_VCENTER,L"Segoe UI Symbol");
            }
        } else text(dc,symbol,shadow,size,RGB(173,192,193),FW_NORMAL,DT_CENTER|DT_SINGLELINE|DT_VCENTER,L"Segoe UI Symbol");
        text(dc,symbol,r,size,white ? RGB(251,248,235) : RGB(27,39,53),FW_NORMAL,DT_CENTER|DT_SINGLELINE|DT_VCENTER,L"Segoe UI Symbol");
    }

    void button(HDC dc, int i, RECT r, std::wstring_view value, bool active = false) {
        buttons[i] = r;
        rounded(dc,r,active ? RGB(84,74,58) : RGB(64,62,58),active ? Accent : Border);
        text(dc,value,r,15,active ? Accent : Text,FW_SEMIBOLD,DT_CENTER|DT_SINGLELINE|DT_VCENTER);
    }

    void draw_analysis(HDC dc) {
        const int top = by, bottom = by + 8 * cell, white = int(std::lround(whiteShare * 8 * cell));
        fill(dc,{bx-22,top-2,bx-8,bottom+2},Border);
        fill(dc,{bx-20,top,bx-10,bottom},BlackSide);
        fill(dc,flipped ? RECT{bx-20,top,bx-10,top+white} : RECT{bx-20,bottom-white,bx-10,bottom},WhiteSide);
        if (latest.move == NoMove) return;
        auto center = [&](int square) { const RECT r = square_rect(square); return POINT{(r.left+r.right)/2,(r.top+r.bottom)/2}; };
        arrow(dc,center(from_sq(latest.move)),center(to_sq(latest.move)),cell);
    }

    void choose_level() {
        HMENU menu = CreatePopupMenu();
        for (int i = 1; i <= MaxLevel; ++i) AppendMenuW(menu, MF_STRING | (i == level ? MF_CHECKED : 0u), UINT_PTR(i), LevelNames[std::size_t(i - 1)]);
        POINT point{buttons[6].left, buttons[6].bottom};
        ClientToScreen(window, &point);
        const int choice = int(TrackPopupMenu(menu, TPM_RETURNCMD | TPM_NONOTIFY, point.x, point.y, 0, window, nullptr));
        DestroyMenu(menu);
        if (choice) level = choice;
        redraw();
    }

    void render(HDC dc, int width, int height) {
        fill(dc,{0,0,width,height},Background);
        cell = std::max(32,std::min((height-158)/8,(width-372)/8));
        panelX = bx+cell*8+28;
        panelWidth = width-panelX-25;
        text(dc,L"Aegis " + wide(Version.substr(0,3)),{32,13,320,59},26,Text,FW_SEMIBOLD);
        if (!network_enabled()) text(dc,L"playing without the network",{panelX,24,width-25,53},14,Accent,FW_NORMAL,DT_RIGHT|DT_SINGLELINE|DT_VCENTER);
        const auto name = [&](Color side) { return std::wstring(side == White ? L"White" : L"Black") + (analysing ? L"" : player == side ? L", you" : L", Aegis"); };
        text(dc,name(flipped ? White : Black),{bx,65,bx+cell*8,by-9},16,Muted,FW_SEMIBOLD);
        RECT boardFrame{bx-2,by-2,bx+cell*8+2,by+cell*8+2};
        fill(dc,boardFrame,Border);
        int checked = board.in_check() ? board.king(board.turn) : NoSquare;
        for (int s = 0; s < 64; ++s) {
            RECT r = square_rect(s);
            bool dark = (file_of(s)+rank_of(s))%2==0;
            COLORREF color = dark ? DarkSquare : LightSquare;
            if (!moves.empty() && (s == from_sq(moves.back()) || s == to_sq(moves.back()))) color = dark ? MoveDark : MoveLight;
            if (s == selected) color = RGB(186,172,74);
            if (s == checked) color = RGB(205,106,103);
            fill(dc,r,color);
            if (board.squares[s] != Empty) draw_piece(dc,board.squares[s],r);
            bool destination = false;
            for (Move m : legal) if (to_sq(m)==s) { destination=true; break; }
            if (destination) circle(dc,(r.left+r.right)/2,(r.top+r.bottom)/2,board.squares[s]==Empty ? std::max(5,cell/9) : cell/2-4,RGB(104,92,58),board.squares[s]!=Empty);
            int column = (r.left-bx)/cell,row=(r.top-by)/cell;
            if (column==0) text(dc,std::wstring(1,wchar_t(L'1'+rank_of(s))),{r.left+4,r.top+3,r.left+19,r.top+20},12,dark?LightSquare:DarkSquare,FW_BOLD);
            if (row==7) text(dc,std::wstring(1,wchar_t(L'a'+file_of(s))),{r.right-18,r.bottom-19,r.right-3,r.bottom-3},12,dark?LightSquare:DarkSquare,FW_BOLD,DT_RIGHT|DT_SINGLELINE|DT_VCENTER);
        }
        if (analysing) draw_analysis(dc);
        text(dc,name(flipped ? Black : White),{bx,by+cell*8+8,bx+cell*8,by+cell*8+37},16,Muted,FW_SEMIBOLD);
        RECT panel{panelX,69,width-25,height-24};
        rounded(dc,panel,Panel,Border);
        int x=panelX+18,w=panelWidth-36,y=84;
        text(dc,status,{x,y,x+w,y+32},20,thinking && !analysing ? Accent : Text,FW_SEMIBOLD); y+=42;
        RECT stats{x,y,x+w,y+83}; rounded(dc,stats,Background,Border);
        text(dc,analysing ? L"Score, from White's side" : L"Score, from your side",{x+12,y+7,x+w-10,y+27},13,Muted);
        text(dc,evaluation,{x+12,y+27,x+w-10,y+63},27,Text,FW_BOLD);
        if (latest.depth) {
            const std::wstring nodes = latest.nodes < 1000 ? std::to_wstring(latest.nodes) : std::to_wstring(latest.nodes/1000) + L"k";
            text(dc,L"depth " + std::to_wstring(latest.depth) + L", " + nodes + L" nodes",{x+12,y+59,x+w-10,y+78},12,Muted);
        }
        y+=98;
        text(dc,L"Play as",{x,y,x+w,y+20},13,Muted); y+=25;
        int half=(w-8)/2;
        button(dc,0,{x,y,x+half,y+37},L"White",!analysing && player==White);
        button(dc,1,{x+half+8,y,x+w,y+37},L"Black",!analysing && player==Black); y+=50;
        button(dc,2,{x,y,x+half,y+39},L"New game");
        button(dc,7,{x+half+8,y,x+w,y+39},L"Analysis",analysing); y+=49;
        button(dc,3,{x,y,x+half,y+36},L"Undo");
        button(dc,4,{x+half+8,y,x+w,y+36},L"Flip board"); y+=49;
        text(dc,L"Level",{x,y,x+half,y+20},13,Muted);
        text(dc,L"Time per move",{x+half+8,y,x+w,y+20},13,Muted); y+=24;
        std::wstring timeText = times[timeIndex]<1000 ? std::to_wstring(times[timeIndex])+L" ms" : std::to_wstring(times[timeIndex]/1000)+L" s";
        button(dc,6,{x,y,x+half,y+36},(level==MaxLevel ? std::wstring(L"Full") : std::to_wstring(level) + L" of " + std::to_wstring(MaxLevel)) + L"   ›");
        button(dc,5,{x+half+8,y,x+w,y+36},level==MaxLevel ? timeText+L"   ›" : std::wstring(L"at once")); y+=49;
        text(dc,L"Moves",{x,y,x+w,y+20},13,Muted); y+=25;
        int rows=std::max(0,(height-43-y)/23), played=int((notation.size()+1)/2);
        for (int i=std::max(0,played-rows); i<played; ++i,y+=23) {
            if (i%2==0) fill(dc,{x,y,x+w,y+22},RGB(59,57,54));
            text(dc,std::to_wstring(i+1)+L".",{x+4,y,x+39,y+22},13,Muted);
            text(dc,wide(notation[2*i]),{x+40,y,x+40+(w-40)/2,y+22},15,Text);
            if (2*i+1<int(notation.size())) text(dc,wide(notation[2*i+1]),{x+40+(w-40)/2,y,x+w,y+22},15,Text);
        }
    }

    void click(int x, int y) {
        POINT point{x,y};
        for (int i=0;i<int(buttons.size());++i) if (PtInRect(&buttons[i],point)) {
            if (i==0 || i==1) { if (analysing || player!=Color(i)) { stop_search(); analysing=false; new_game(Color(i)); } }
            else if (i==2) new_game(player);
            else if (i==3) undo();
            else if (i==4) { flipped=!flipped; redraw(); }
            else if (i==5) { if (level==MaxLevel) timeIndex=(timeIndex+1)%int(times.size()); redraw(); }
            else if (i==6) choose_level();
            else analyse(!analysing);
            down=NoSquare;
            return;
        }
        down=square_at(x,y);
        choose(down);
    }

public:
    void attach(HWND hwnd) { window=hwnd; new_game(White); }
    ~App() { stop_search(); }

    LRESULT handle(UINT message, WPARAM wp, LPARAM lp) {
        switch (message) {
            case WM_PAINT: {
                PAINTSTRUCT paint{}; HDC screen=BeginPaint(window,&paint);
                RECT r{}; GetClientRect(window,&r);
                HDC buffer=CreateCompatibleDC(screen);
                HBITMAP bitmap=CreateCompatibleBitmap(screen,r.right,r.bottom);
                auto old=SelectObject(buffer,bitmap);
                render(buffer,r.right,r.bottom);
                BitBlt(screen,0,0,r.right,r.bottom,buffer,0,0,SRCCOPY);
                SelectObject(buffer,old); DeleteObject(bitmap); DeleteDC(buffer); EndPaint(window,&paint);
                return 0;
            }
            case WM_ERASEBKGND: return 1;
            case WM_SIZE: redraw(); return 0;
            case WM_GETMINMAXINFO: {
                auto* value=reinterpret_cast<MINMAXINFO*>(lp);
                value->ptMinTrackSize={870,710}; return 0;
            }
            case WM_LBUTTONDOWN: SetCapture(window); click(GET_X_LPARAM(lp),GET_Y_LPARAM(lp)); return 0;
            case WM_LBUTTONUP: {
                ReleaseCapture(); int destination=square_at(GET_X_LPARAM(lp),GET_Y_LPARAM(lp));
                if (down!=NoSquare && destination!=down && destination!=NoSquare) choose(destination);
                down=NoSquare; return 0;
            }
            case WM_KEYDOWN:
                if (wp==VK_F2) new_game(player);
                else if (wp=='U') undo();
                else if (wp=='A') analyse(!analysing);
                else if (wp=='F') { flipped=!flipped; redraw(); }
                else if (wp==VK_ESCAPE) { selected=NoSquare; legal.size=0; redraw(); }
                return 0;
            case SearchDone: completed(); return 0;
            case SearchProgress: progressed(); return 0;
            case WM_DESTROY: stop_search(); PostQuitMessage(0); return 0;
        }
        return DefWindowProcW(window,message,wp,lp);
    }
};

LRESULT CALLBACK window_proc(HWND window,UINT message,WPARAM wp,LPARAM lp) {
    auto* app=reinterpret_cast<App*>(GetWindowLongPtrW(window,GWLP_USERDATA));
    if (message==WM_NCCREATE) {
        auto* create=reinterpret_cast<CREATESTRUCTW*>(lp);
        app=static_cast<App*>(create->lpCreateParams);
        SetWindowLongPtrW(window,GWLP_USERDATA,reinterpret_cast<LONG_PTR>(app));
        app->attach(window);
    }
    return app?app->handle(message,wp,lp):DefWindowProcW(window,message,wp,lp);
}

}
}

int WINAPI wWinMain(HINSTANCE instance,HINSTANCE,LPWSTR,int show) {
    SetProcessDPIAware();
    aegis::init_endgames();
    std::string error;
    if (!aegis::initialize_network(error)) {
        MessageBoxW(nullptr,L"aegis.nnue could not be loaded, so Aegis will play a lot weaker.\n"
            L"Put the file next to this program and start it again.",L"Aegis",MB_ICONWARNING);
    }
    WNDCLASSEXW wc{};
    wc.cbSize=sizeof(wc); wc.hInstance=instance; wc.lpfnWndProc=aegis::window_proc;
    wc.lpszClassName=L"AegisChessWindow"; wc.hCursor=LoadCursorW(nullptr,IDC_ARROW);
    wc.hIcon=LoadIconW(nullptr,IDI_APPLICATION); wc.hIconSm=wc.hIcon;
    if (!RegisterClassExW(&wc)) return 1;
    aegis::App app;
    HWND window=CreateWindowExW(0,wc.lpszClassName,L"Aegis",WS_OVERLAPPEDWINDOW,CW_USEDEFAULT,CW_USEDEFAULT,1070,820,nullptr,nullptr,instance,&app);
    if (!window) return 1;
    ShowWindow(window,show); UpdateWindow(window);
    MSG message{};
    while (GetMessageW(&message,nullptr,0,0)>0) { TranslateMessage(&message); DispatchMessageW(&message); }
    return int(message.wParam);
}
