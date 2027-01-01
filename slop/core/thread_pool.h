#pragma once

#include <pthread.h>

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <mutex>
#include <vector>

#include "slop/core/types.h"

namespace slop {

// How much work one particular loop does. Keep one per loop between calls, so
// that the pool can tell from the last calls whether threads are worth waking.
struct LoopWork {
  // The last call and the one before it, summed over threads. 0 means unknown.
  // The pool uses the smaller, since the first call or an interruption can take
  // far longer.
  double seconds = 0.0;
  double before = 0.0;

  void Add(double new_seconds) {
    before = seconds;
    seconds = new_seconds;
  }
};

// Runs loops on several threads, which sleep in between. For one caller at a
// time.
//
// Which thread runs which index changes from call to call, as does whether a
// loop runs in parallel at all: that depends on measured time. So results are
// the same every time only if body(i) writes nothing that another index reads
// or writes. Add up sums afterwards, in order.
class ThreadPool {
 public:
  // The caller is one of the threads, so 1 starts none. Others start when a
  // loop first needs them.
  explicit ThreadPool(int num_threads);
  ~ThreadPool();
  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  int num_threads() const { return num_threads_; }

  // Calls body(i) for 0 <= i < count, and returns when all calls are done. If
  // some throw, rethrows what the smallest such i threw, after every smaller i
  // was run. Later ones may or may not run. Does not allocate, except to start
  // the threads. A loop inside of a body runs serially.
  template <typename Body>
  void For(Index count, LoopWork* work, const Body& body) {
    if (num_threads_ == 1 || count < 2) {
      for (Index i = 0; i < count; ++i) CallBody<Body>(&body, i);
      return;
    }
    Run(count, work, &body, &CallBody<Body>);
  }

 private:
  using Call = void (*)(const void*, Index);

  // Never inlined: For() would then need the stack of `body` twice, once itself
  // and once for the call that reaches `body` through Run().
  template <typename Body>
  EIGEN_DONT_INLINE static void CallBody(const void* body, Index i) {
    (*static_cast<const Body*>(body))(i);
  }

  // The loop that is running.
  struct Loop {
    const void* body = nullptr;
    Call call = nullptr;
    Index count = 0;
    Index chunk = 1;  // Indices handed out at a time.
    std::atomic<Index> next = 0;
    std::atomic<Index> failed = 0;  // Smallest index that threw, or count.
    std::exception_ptr error;       // Guarded by mutex_, like seconds.
    double seconds = 0.0;
  };

  void Run(Index count, LoopWork* work, const void* body, Call call);
  void StartWorkers();
  void TakePart();  // Runs indices until none are left.
  void Work();      // A worker's life.

  int num_threads_;
  std::vector<pthread_t> workers_;
  Loop loop_;

  std::mutex mutex_;
  std::condition_variable wake_;
  std::condition_variable done_;
  // Guarded by mutex_.
  int openings_ = 0;  // Workers that may still join the loop.
  int active_ = 0;    // Workers that joined and have not left.
  bool stop_ = false;
};

}  // namespace slop
