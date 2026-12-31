#include "talweg/core/thread_pool.h"

#include <atomic>
#include <chrono>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "gtest/gtest.h"

namespace talweg {
namespace {

// Work that the pool believes is worth sharing.
LoopWork Plenty() { return {.seconds = 1.0, .before = 1.0}; }

TEST(ThreadPoolTest, RunsEveryIndexOnce) {
  for (const int threads : {1, 2, 4, 9}) {
    ThreadPool pool(threads);
    EXPECT_EQ(pool.num_threads(), threads);
    for (const Index count : {0, 1, 2, 3, 7, 100, 1001}) {
      for (int repeat = 0; repeat < 50; ++repeat) {
        std::vector<int> calls(count, 0);
        LoopWork work = Plenty();
        pool.For(count, &work, [&](Index i) { ++calls[i]; });
        EXPECT_EQ(calls, std::vector<int>(count, 1));
      }
    }
  }
}

TEST(ThreadPoolTest, SeveralThreadsTakePart) {
  ThreadPool pool(4);
  LoopWork work = Plenty();
  std::atomic<int> running = 0;
  std::atomic<bool> met = false;
  // Nobody finishes alone, however late the others wake up.
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(30);
  pool.For(8, &work, [&](Index) {
    if (++running > 1) met = true;
    while (!met && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::yield();
    }
    --running;
  });
  EXPECT_TRUE(met);
}

TEST(ThreadPoolTest, SmallLoopsStayOnTheCallingThread) {
  ThreadPool pool(4);
  for (LoopWork work : {LoopWork{}, LoopWork{.seconds = 1e-6, .before = 1e-6},
                        // One slow call may be bad luck.
                        LoopWork{.seconds = 1.0, .before = 1e-6}}) {
    pool.For(4, &work, [&, id = std::this_thread::get_id()](Index) {
      EXPECT_EQ(std::this_thread::get_id(), id);
    });
  }
}

TEST(ThreadPoolTest, ThrowsWhatASerialLoopWould) {
  for (const int threads : {1, 4}) {
    ThreadPool pool(threads);
    for (int repeat = 0; repeat < 200; ++repeat) {
      std::vector<int> calls(64, 0);
      LoopWork work = Plenty();
      try {
        pool.For(64, &work, [&](Index i) {
          ++calls[i];
          if (i == 23 || i == 24 || i == 60) {
            throw std::runtime_error(std::to_string(i));
          }
        });
        FAIL();
      } catch (const std::runtime_error& error) {
        EXPECT_STREQ(error.what(), "23");
      }
      for (int i = 0; i <= 23; ++i) EXPECT_EQ(calls[i], 1);
      // The pool is still fine.
      std::atomic<int> sum = 0;
      work = Plenty();
      pool.For(10, &work, [&](Index) { ++sum; });
      EXPECT_EQ(sum, 10);
    }
  }
}

TEST(ThreadPoolTest, LoopsInsideOfLoopsAreSerial) {
  ThreadPool pool(4);
  std::atomic<int> sum = 0;
  LoopWork outer = Plenty();
  pool.For(16, &outer, [&](Index) {
    LoopWork inner = Plenty();
    pool.For(16, &inner, [&](Index) { ++sum; });
  });
  EXPECT_EQ(sum, 256);
}

TEST(ThreadPoolTest, WorkersHaveALargeStack) {
  ThreadPool pool(4);
  LoopWork work = Plenty();
  pool.For(16, &work, [](Index) {
    volatile char large[4 << 20];
    for (size_t i = 0; i < sizeof(large); i += 4096) large[i] = 1;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  });
}

}  // namespace
}  // namespace talweg
