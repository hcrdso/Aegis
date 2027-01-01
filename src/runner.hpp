#pragma once

#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <utility>

namespace aegis {

// Keeps one thread alive between searches. On a Ryzen 7 5700X a new thread per move landed on the second
// logical processor of a core about half of the time, and the search runs 10% slower there.
class Runner {
    std::mutex mutex;
    std::condition_variable changed;
    std::function<void()> job;
    bool busy = false, closing = false;
    std::thread thread;

    void loop() {
        std::unique_lock lock(mutex);
        while (true) {
            changed.wait(lock, [this] { return busy || closing; });
            if (!busy) return;
            auto current = std::move(job);
            lock.unlock();
            current();
            current = nullptr;
            lock.lock();
            busy = false;
            changed.notify_all();
        }
    }

public:
    Runner() = default;
    Runner(const Runner&) = delete;
    Runner& operator=(const Runner&) = delete;
    ~Runner() {
        if (!thread.joinable()) return;
        { std::scoped_lock lock(mutex); closing = true; }
        changed.notify_all();
        thread.join();
    }

    void start(std::function<void()> next) {
        wait();
        { std::scoped_lock lock(mutex); job = std::move(next); busy = true; }
        if (thread.joinable()) changed.notify_all();
        else thread = std::thread([this] { loop(); });
    }

    void wait() {
        std::unique_lock lock(mutex);
        changed.wait(lock, [this] { return !busy; });
    }
};

}
