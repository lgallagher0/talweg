// Forward automatic differentiation of functions written as templates.

#pragma once

#include <algorithm>
#include <cstddef>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

#include "ceres/jet.h"
#include "slop/core/types.h"
#include "slop/problem/second_order.h"
#include "slop/problem/terms.h"

namespace slop {
namespace autodiff_internal {

// Derivatives found per call of the function. More calls are made for more
// variables.
inline constexpr int kStride = 4;
using Jet = ceres::Jet<double, kStride>;
using SecondJet = SecondOrder<kStride>;

// What a function gets as arguments. Both can be indexed with [], and support
// everything else that an Eigen vector does.
template <typename T>
using Input = Eigen::Map<const Eigen::Matrix<T, Eigen::Dynamic, 1>>;
template <typename T>
using Output = Eigen::Map<Eigen::Matrix<T, Eigen::Dynamic, 1>>;

// Memory that is kept for the next use by the same thread. A function that is
// being differentiated may itself use Autodiff.
template <typename T>
class Scratch {
 public:
  explicit Scratch(Index size) {
    if (!Pool().empty()) {
      data_ = std::move(Pool().back());
      Pool().pop_back();
    }
    if (static_cast<Index>(data_.size()) < size) data_.resize(size);
  }
  ~Scratch() { Pool().push_back(std::move(data_)); }
  Scratch(const Scratch&) = delete;
  Scratch& operator=(const Scratch&) = delete;

  T* data() { return data_.data(); }
  T& operator[](Index i) { return data_[i]; }

 private:
  static std::vector<std::vector<T>>& Pool() {
    thread_local std::vector<std::vector<T>> pool;
    return pool;
  }
  std::vector<T> data_;
};

// The derivatives of call(in, out), a function of n numbers with m values. Only
// the first `active` of the n can have an effect.
template <typename Call>
void Jacobian(const Call& call, const Eigen::Ref<const Eigen::VectorXd>& z,
              Index active, VectorRef values, const MatrixRef& jacobian) {
  const Index m = values.size();
  Scratch<Jet> in(z.size());
  Scratch<Jet> out(m);
  for (Index i = 0; i < z.size(); ++i) in[i] = Jet(z[i]);
  auto matrix = jacobian.dense();
  matrix.rightCols(z.size() - active).setZero();
  for (Index start = 0; start == 0 || start < active; start += kStride) {
    const Index count = std::min<Index>(kStride, active - start);
    for (Index k = 0; k < count; ++k) in[start + k].v[k] = 1.0;
    std::fill_n(out.data(), m, Jet(0.0));
    call(static_cast<const Jet*>(in.data()), out.data());
    for (Index k = 0; k < count; ++k) {
      in[start + k].v[k] = 0.0;
      for (Index i = 0; i < m; ++i) matrix(i, start + k) = out[i].v[k];
    }
    for (Index i = 0; i < m; ++i) values[i] = out[i].a;
  }
}

// Adds the lower triangle of sum_i weights[i] * Hessian(value i).
template <typename Call>
void AddHessian(const Call& call, const Eigen::Ref<const Eigen::VectorXd>& z,
                Index active, const ConstVectorRef& weights,
                const MatrixRef& hessian) {
  const Index m = weights.size();
  Scratch<SecondJet> in(z.size());
  Scratch<SecondJet> out(m);
  for (Index i = 0; i < z.size(); ++i) in[i] = SecondJet(z[i]);
  auto matrix = hessian.dense();
  for (Index rows = 0; rows < active; rows += kStride) {
    const Index num_rows = std::min<Index>(kStride, active - rows);
    for (Index a = 0; a < num_rows; ++a) in[rows + a].v[a] = 1.0;
    for (Index cols = 0; cols <= rows; cols += kStride) {
      const Index num_cols = std::min<Index>(kStride, active - cols);
      for (Index b = 0; b < num_cols; ++b) in[cols + b].w[b] = 1.0;
      std::fill_n(out.data(), m, SecondJet(0.0));
      call(static_cast<const SecondJet*>(in.data()), out.data());
      for (Index b = 0; b < num_cols; ++b) in[cols + b].w[b] = 0.0;
      for (Index i = 0; i < m; ++i) {
        if (weights[i] == 0.0) continue;
        for (Index b = 0; b < num_cols; ++b) {
          for (Index a = 0; a < num_rows; ++a) {
            if (rows + a < cols + b) continue;
            matrix(rows + a, cols + b) += weights[i] * out[i].h(a, b);
          }
        }
      }
    }
    for (Index a = 0; a < num_rows; ++a) in[rows + a].v[a] = 0.0;
  }
}

template <typename F>
class StageFunction final : public StageTerm {
 public:
  StageFunction(Index size, F function)
      : size_(size), function_(std::move(function)) {}

  Index size() const override { return size_; }
  bool has_hessian() const override { return true; }
  bool uses_coordinates() const override { return true; }

  void Evaluate(const StagePoint& at, const SharedValues&, VectorRef values,
                MatrixRef* jacobian) const override {
    if (jacobian == nullptr) {
      values.setZero();  // Jacobian() also starts outputs at zero.
      Input<double> x(at.x.data(), at.x.size());
      Input<double> u(at.u.data(), at.u.size());
      Input<double> p(at.parameters.data(), at.parameters.size());
      Output<double> out(values.data(), values.size());
      Apply(x, u, p, out);
      return;
    }
    Scratch<double> z(NumInputs(at));
    Jacobian(MakeCall(at), Join(at, z), NumActive(at), values, *jacobian);
  }

  void AddHessian(const StagePoint& at, const SharedValues&,
                  const ConstVectorRef& weights,
                  MatrixRef hessian) const override {
    Scratch<double> z(NumInputs(at));
    autodiff_internal::AddHessian(MakeCall(at), Join(at, z), NumActive(at),
                                  weights, hessian);
  }

 private:
  template <typename T>
  static constexpr bool kTakesParameters =
      std::is_invocable_v<const F&, Input<T>&, Input<T>&, Input<T>&,
                          Output<T>&>;
  static_assert(kTakesParameters<double> ||
                    std::is_invocable_v<const F&, Input<double>&,
                                        Input<double>&, Output<double>&>,
                "Autodiff needs function(x, u, out) or "
                "function(x, u, parameters, out) for a stage");

  template <typename T>
  void Apply(Input<T>& x, Input<T>& u, Input<T>& p, Output<T>& out) const {
    if constexpr (kTakesParameters<T>) {
      function_(x, u, p, out);
    } else {
      function_(x, u, out);
    }
  }

  static Index NumInputs(const StagePoint& at) {
    return at.x.size() + at.u.size() + at.parameters.size();
  }
  static Index NumActive(const StagePoint& at) {
    return kTakesParameters<double> ? NumInputs(at) : at.x.size() + at.u.size();
  }
  static Output<double> Join(const StagePoint& at, Scratch<double>& z) {
    Output<double> joined(z.data(), NumInputs(at));
    joined.head(at.x.size()) = at.x;
    joined.segment(at.x.size(), at.u.size()) = at.u;
    joined.tail(at.parameters.size()) = at.parameters;
    return joined;
  }
  auto MakeCall(const StagePoint& at) const {
    return [this, nx = at.x.size(), nu = at.u.size(),
            np = at.parameters.size()]<typename T>(const T* in, T* values) {
      Input<T> x(in, nx);
      Input<T> u(in + nx, nu);
      Input<T> p(in + nx + nu, np);
      Output<T> out(values, size_);
      Apply(x, u, p, out);
    };
  }

  Index size_;
  F function_;
};

template <typename F>
class BlockFunction final : public BlockTerm {
 public:
  BlockFunction(Index size, F function)
      : size_(size), function_(std::move(function)) {}

  Index size() const override { return size_; }
  bool has_hessian() const override { return true; }
  bool uses_coordinates() const override { return true; }
  bool Accepts(Index num_blocks) const override {
    return AcceptsAny(num_blocks, std::make_index_sequence<kMaxBlocks>());
  }

  void Evaluate(absl::Span<const ConstVectorRef> blocks, VectorRef values,
                MatrixRef* jacobian) const override {
    Scratch<double> z(NumInputs(blocks));
    const Output<double> joined = Join(blocks, z);
    if (jacobian == nullptr) {
      values.setZero();  // Jacobian() also starts outputs at zero.
      MakeCall(blocks)(static_cast<const double*>(joined.data()),
                       values.data());
    } else {
      Jacobian(MakeCall(blocks), joined, joined.size(), values, *jacobian);
    }
  }

  void AddHessian(absl::Span<const ConstVectorRef> blocks,
                  const ConstVectorRef& weights,
                  MatrixRef hessian) const override {
    Scratch<double> z(NumInputs(blocks));
    const Output<double> joined = Join(blocks, z);
    autodiff_internal::AddHessian(MakeCall(blocks), joined, joined.size(),
                                  weights, hessian);
  }

 private:
  static constexpr size_t kMaxBlocks = 8;

  template <typename T, size_t>
  using InputAt = Input<T>&;
  template <typename T, typename Indices>
  struct Invocable;
  template <typename T, size_t... I>
  struct Invocable<T, std::index_sequence<I...>>
      : std::is_invocable<const F&, InputAt<T, I>..., Output<T>&> {};
  template <size_t kBlocks>
  static constexpr bool kAccepts =
      Invocable<double, std::make_index_sequence<kBlocks>>::value;

  template <size_t... I>
  static constexpr bool AcceptsAny(Index num_blocks,
                                   std::index_sequence<I...>) {
    return ((num_blocks == static_cast<Index>(I + 1) && kAccepts<I + 1>) ||
            ...);
  }
  static_assert(
      []<size_t... I>(std::index_sequence<I...>) {
        return (kAccepts<I + 1> || ...);
      }(std::make_index_sequence<kMaxBlocks>()),
      "Autodiff needs function(block_0, block_1, ..., out) for an "
      "Nlp, with at most 8 blocks");

  static Index NumInputs(absl::Span<const ConstVectorRef> blocks) {
    Index size = 0;
    for (const ConstVectorRef& block : blocks) size += block.size();
    return size;
  }
  static Output<double> Join(absl::Span<const ConstVectorRef> blocks,
                             Scratch<double>& z) {
    Index next = 0;
    for (const ConstVectorRef& block : blocks) {
      std::copy_n(block.data(), block.size(), z.data() + next);
      next += block.size();
    }
    return Output<double>(z.data(), next);
  }

  template <size_t kBlocks, typename T>
  void ApplyWith(absl::Span<const ConstVectorRef> blocks, const T* in,
                 T* values) const {
    if constexpr (kBlocks <= kMaxBlocks) {
      if (static_cast<size_t>(blocks.size()) != kBlocks) {
        ApplyWith<kBlocks + 1>(blocks, in, values);
        return;
      }
      if constexpr (kAccepts<kBlocks>) {
        [&]<size_t... I>(std::index_sequence<I...>) {
          Index start[kBlocks];
          Index next = 0;
          for (size_t b = 0; b < kBlocks; ++b) {
            start[b] = next;
            next += blocks[b].size();
          }
          Input<T> inputs[] = {Input<T>(in + start[I], blocks[I].size())...};
          Output<T> out(values, size_);
          function_(inputs[I]..., out);
        }(std::make_index_sequence<kBlocks>());
      }
    }
  }
  auto MakeCall(absl::Span<const ConstVectorRef> blocks) const {
    return [this, blocks]<typename T>(const T* in, T* values) {
      this->template ApplyWith<1>(blocks, in, values);
    };
  }

  Index size_;
  F function_;
};

}  // namespace autodiff_internal

template <typename F>
struct AutodiffFunction {
  Index size;
  F function;

  // NOLINTNEXTLINE: implicit, so that builders accept it as a term.
  operator std::shared_ptr<const StageTerm>() const {
    return std::make_shared<autodiff_internal::StageFunction<F>>(size,
                                                                 function);
  }
  // NOLINTNEXTLINE
  operator std::shared_ptr<const BlockTerm>() const {
    return std::make_shared<autodiff_internal::BlockFunction<F>>(size,
                                                                 function);
  }
};

// Wraps function(x, u, out) or function(x, u, parameters, out) for a stage, and
// function(block_0, block_1, ..., out) for an Nlp. Every argument is an Eigen
// vector of a type that the function must leave open, so use `auto&&` and calls
// such as `using std::sin; sin(x[0])`. `size` is the number of outputs. Outputs
// start at 0, so write a constant as `out[0] += 1.0`: `out[0] = 1.0` does not
// compile, since Ceres's Jet cannot be assigned a plain number.
//
// First and second derivatives are exact. On a manifold, the function gets the
// coordinates of points, such as the four numbers of a quaternion, and so does
// a next state it writes. The library turns the derivatives into those of
// steps.
//
// The function is called from several threads, with no memory between calls.
template <typename F>
AutodiffFunction<std::decay_t<F>> Autodiff(Index size, F&& function) {
  return {size, std::forward<F>(function)};
}

}  // namespace slop
