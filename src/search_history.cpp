#include "search_history.hpp"

#include <cstring>

namespace aegis {

void SearchHistory::clear() {
    std::memset(static_cast<void*>(this),0,sizeof(*this));
    for (auto& check : continuation) for (auto& capturing : check) for (auto& row : capturing) row.fill(-586);
    for (auto& row : pawn) row.fill(-1338);
    for (auto& from : capture) for (auto& to : from) for (auto& kind : to) kind.fill(-742);
}

void SearchMemory::prepare(int threads) {
    while (workers.size() < std::size_t(threads)) workers.push_back(std::make_unique<Worker>());
}

void SearchMemory::clear() { for (auto& worker : workers) worker->history.clear(); }

}
