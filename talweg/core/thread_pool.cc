#include "talweg/core/thread_pool.h"

#include <algorithm>
#include <chrono>
#include <utility>

namespace talweg {
namespace {

using Clock = std::chrono::steady_clock;

// Waking a thread costs about 10 us, so each one needs this much work.
constexpr double kSecondsPerThread = 40e-6;
// Chunks per thread. More of them balance better, and cost more.
constexpr Index kChunks = 4;
// That of a main thread. New threads get only 512 KB on macOS, and user code
// that works on one thread must not overflow on several.
constexpr size_t kStackSize = size_t{8} << 20;

thread_local bool in_loop = false;

}  // namespace

ThreadPool::ThreadPool(int num_threads)
    : num_threads_(std::max(1, num_threads)) {}

void ThreadPool::StartWorkers() {
  workers_.reserve(num_threads_ - 1);
  pthread_attr_t attributes;
  pthread_attr_init(&attributes);
  pthread_attr_setstacksize(&attributes, kStackSize);
  for (int i = 1; i < num_threads_; ++i) {
    pthread_t thread;
    const int error = pthread_create(
        &thread, &attributes,
        [](void* pool) -> void* {
          static_cast<ThreadPool*>(pool)->Work();
          return nullptr;
        },
        this);
    if (error != 0) {  // The system has no more, so use those we got.
      num_threads_ = i;
      break;
    }
    workers_.push_back(thread);
  }
  pthread_attr_destroy(&attributes);
}

ThreadPool::~ThreadPool() {
  {
    const std::lock_guard<std::mutex> lock(mutex_);
    stop_ = true;
  }
  wake_.notify_all();
  for (const pthread_t thread : workers_) pthread_join(thread, nullptr);
}

void ThreadPool::Run(Index count, LoopWork* work, const void* body, Call call) {
  if (in_loop) {
    for (Index i = 0; i < count; ++i) call(body, i);
    return;
  }
  const double expected = std::min(work->seconds, work->before);
  Index helpers = static_cast<Index>(
      std::min(expected / kSecondsPerThread, double{1 << 20}) - 1.0);
  helpers = std::min({helpers, count - 1, Index{num_threads_ - 1}});
  if (helpers > 0 && workers_.empty()) {
    StartWorkers();
    helpers = std::min(helpers, static_cast<Index>(workers_.size()));
  }
  if (helpers <= 0) {
    const Clock::time_point start = Clock::now();
    for (Index i = 0; i < count; ++i) call(body, i);
    work->Add(std::chrono::duration<double>(Clock::now() - start).count());
    return;
  }

  loop_.body = body;
  loop_.call = call;
  loop_.count = count;
  loop_.chunk = std::max(Index{1}, count / (kChunks * (helpers + 1)));
  loop_.next = 0;
  loop_.failed = count;
  loop_.seconds = 0.0;
  {
    const std::lock_guard<std::mutex> lock(mutex_);
    openings_ = static_cast<int>(helpers);
  }
  for (Index i = 0; i < helpers; ++i) wake_.notify_one();
  TakePart();

  std::exception_ptr error;
  {
    std::unique_lock<std::mutex> lock(mutex_);
    openings_ = 0;  // Whoever has not woken up yet is not needed.
    done_.wait(lock, [this] { return active_ == 0; });
    error = std::exchange(loop_.error, nullptr);
    work->Add(loop_.seconds);
  }
  if (error != nullptr) std::rethrow_exception(error);
}

void ThreadPool::TakePart() {
  in_loop = true;
  const Clock::time_point start = Clock::now();
  while (true) {
    const Index begin = loop_.next.fetch_add(loop_.chunk);
    if (begin >= loop_.count) break;
    const Index end = std::min(begin + loop_.chunk, loop_.count);
    // Smaller indices than one that failed still have to run.
    for (Index i = begin; i < end && i < loop_.failed; ++i) {
      try {
        loop_.call(loop_.body, i);
      } catch (...) {
        const std::lock_guard<std::mutex> lock(mutex_);
        if (i < loop_.failed) {
          loop_.failed = i;
          loop_.error = std::current_exception();
        }
      }
    }
  }
  const double seconds =
      std::chrono::duration<double>(Clock::now() - start).count();
  in_loop = false;
  const std::lock_guard<std::mutex> lock(mutex_);
  loop_.seconds += seconds;
}

void ThreadPool::Work() {
  std::unique_lock<std::mutex> lock(mutex_);
  while (true) {
    wake_.wait(lock, [this] { return stop_ || openings_ > 0; });
    if (stop_) return;
    --openings_;
    ++active_;
    lock.unlock();
    TakePart();
    lock.lock();
    if (--active_ == 0) done_.notify_one();
  }
}

}  // namespace talweg
