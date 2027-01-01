// Functions that the builders assemble into a Stage or an Nlp.

#pragma once

#include <atomic>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/types/span.h"
#include "slop/core/matrix_ref.h"
#include "slop/core/types.h"
#include "slop/problem/stage.h"
#include "slop/problem/structure.h"

namespace slop {

// Stands in for a derivative that the library should approximate.
struct FiniteDifference {};

// ---- Terms of a stage ----

template <typename T>
class Shared;

// Work shared by several terms of a stage: any copyable class with
//   void Compute(const StagePoint& at);
// StageBuilder::Share returns a handle to it. Each cloned stage has its own
// copy, which is brought up to date before the terms that read it.
class SharedValues {
 public:
  class Slot {
   public:
    virtual ~Slot() = default;
    virtual void Compute(const StagePoint& at) = 0;
    virtual std::unique_ptr<Slot> Clone() const = 0;
    // The same in all clones, and different for every value that is shared.
    int64_t id = 0;
  };

  template <typename T>
  class TypedSlot final : public Slot {
   public:
    explicit TypedSlot(T value) : value(std::move(value)) {}
    void Compute(const StagePoint& at) override { value.Compute(at); }
    std::unique_ptr<Slot> Clone() const override {
      return std::make_unique<TypedSlot>(*this);
    }
    T value;
  };

  // Adds a value to those of a builder.
  template <typename T>
  Shared<T> Share(T value);

  std::vector<std::unique_ptr<Slot>> slots;

 private:
  static inline std::atomic<int64_t> next_id_ = 0;  // For values of any type.
};

// A handle to a value given to StageBuilder::Share or Phase::Share. Call it
// with the SharedValues that a term receives. Only terms of the same builder or
// phase may use it.
template <typename T>
class Shared {
 public:
  Shared(Index slot, int64_t id) : slot_(slot), id_(id) {}
  const T& operator()(const SharedValues& values) const {
    if (values.slots.empty()) {
      throw std::logic_error(
          "Shared values belong to a stage's own point, so a function that is "
          "integrated can read them only with one step of Euler's methods");
    }
    if (slot_ >= static_cast<Index>(values.slots.size()) ||
        values.slots[slot_]->id != id_) {
      throw std::logic_error(
          "A term reads a value that was shared with another builder or phase");
    }
    return static_cast<const SharedValues::TypedSlot<T>&>(*values.slots[slot_])
        .value;
  }

 private:
  Index slot_;
  int64_t id_;
};

template <typename T>
Shared<T> SharedValues::Share(T value) {
  slots.push_back(std::make_unique<TypedSlot<T>>(std::move(value)));
  slots.back()->id = next_id_++;
  return Shared<T>(static_cast<Index>(slots.size()) - 1, slots.back()->id);
}

// A vector function of one stage. It is shared by every clone of the stage and
// called from several threads, so it is immutable and keeps no cache. Work to
// be cached goes in a Shared value.
class StageTerm {
 public:
  virtual ~StageTerm() = default;
  virtual Index size() const = 0;

  // If false, the library uses finite differences and never asks.
  virtual bool has_jacobian() const { return true; }
  virtual bool has_hessian() const { return false; }
  // If true, derivatives are with respect to the coordinates of the state as a
  // point, not to steps, and a next state's Jacobian has one row per
  // coordinate. The builder converts them. Every entry has to be written. Makes
  // no difference for Euclidean states.
  virtual bool uses_coordinates() const { return false; }
  // An error if the term does not fit such a stage. The builder reports it. The
  // builder itself checks the sizes of dynamics and costs.
  virtual absl::Status Validate(const StageStructure& /*stage*/) const {
    return absl::OkStatus();
  }

  // As for the methods of Stage. The Jacobian has the same columns.
  virtual void Evaluate(const StagePoint& at, const SharedValues& shared,
                        VectorRef values, MatrixRef* jacobian) const = 0;

  // Adds the lower triangle of sum_i weights[i] * Hessian(value_i).
  virtual void AddHessian(const StagePoint& /*at*/,
                          const SharedValues& /*shared*/,
                          const ConstVectorRef& /*weights*/,
                          MatrixRef /*hessian*/) const {}
};

// ---- Terms of a general problem ----

// A vector function of some of the variable blocks of an Nlp. Also immutable
// and shared.
class BlockTerm {
 public:
  virtual ~BlockTerm() = default;
  virtual Index size() const = 0;
  virtual bool has_jacobian() const { return true; }
  virtual bool has_hessian() const { return false; }
  virtual bool uses_coordinates() const { return false; }  // As for StageTerm.
  // Whether Evaluate can be called with this many blocks.
  virtual bool Accepts(Index /*num_blocks*/) const { return true; }
  // The same, given how many coordinates each block has.
  virtual bool AcceptsSizes(absl::Span<const Index> /*point_sizes*/) const {
    return true;
  }

  // The Jacobian is dense, with one column per step coordinate of each block,
  // in the order the blocks were given.
  virtual void Evaluate(absl::Span<const ConstVectorRef> blocks,
                        VectorRef values, MatrixRef* jacobian) const = 0;
  virtual void AddHessian(absl::Span<const ConstVectorRef> /*blocks*/,
                          const ConstVectorRef& /*weights*/,
                          MatrixRef /*hessian*/) const {}
};

}  // namespace slop
