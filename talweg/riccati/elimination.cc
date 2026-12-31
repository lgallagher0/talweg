#include "talweg/riccati/elimination.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace talweg::riccati {

void RowTape::Reserve(Index numbers, Index indices) {
  numbers_.reset(new double[numbers]);
  indices_.reset(new int[indices]);
  capacity_ = numbers;
  index_capacity_ = indices;
  Rewind(false);
}

void RowTape::Rewind(bool keep) {
  next_number_ = next_index_ = 0;
  if (!keep) num_indices_ = 0;
}

template <typename Visit>
void RowTape::ForEachPart(const SizedRows& rows, Index num_pivots, Index rank,
                          const MatrixMap& transform, const Visit& visit) {
  const Index left = rows.value.rows() - rank;
  const Index passive = rows.value.cols() - num_pivots;
  visit(transform);
  visit(Block(rows.value, 0, rank, rank, rows.value.cols() - rank));
  if (passive > 0) {
    visit(Block(rows.value, rank, num_pivots, left, passive));
    visit(Block(rows.size, rank, num_pivots, left, passive));
  } else {
    visit(Block(rows.size, 0, 0, rank, num_pivots));
  }
}

Index RowTape::Play(SizedRows rows, Index num_pivots, MatrixMap transform,
                    int* swaps) {
  eigen_assert(knows_next());
  const Index rank = indices_[next_index_++];
  for (Index r = 0; r < rank; ++r) swaps[r] = indices_[next_index_++];
  ForEachPart(rows, num_pivots, rank, transform, [&](MatrixMap part) {
    for (Index j = 0; j < part.cols(); ++j) {
      const double* from = numbers_.get() + next_number_;
      std::copy(from, from + part.rows(), part.data() + j * part.outerStride());
      next_number_ += part.rows();
    }
  });
  Block(rows.value, 0, 0, rank, rank).setIdentity();
  return rank;
}

void RowTape::Record(const SizedRows& rows, Index num_pivots, Index rank,
                     const MatrixMap& transform, const int* swaps) {
  eigen_assert(!knows_next());
  indices_[next_index_++] = static_cast<int>(rank);
  for (Index r = 0; r < rank; ++r) indices_[next_index_++] = swaps[r];
  ForEachPart(rows, num_pivots, rank, transform, [&](const MatrixMap& part) {
    for (Index j = 0; j < part.cols(); ++j) {
      const double* from = part.data() + j * part.outerStride();
      std::copy(from, from + part.rows(), numbers_.get() + next_number_);
      next_number_ += part.rows();
    }
  });
  num_indices_ = next_index_;
  eigen_assert(next_index_ <= index_capacity_ && next_number_ <= capacity_);
}

Index Elimination::MaxFactors(Index nu, Index nx, Index num_exact,
                              Index num_regularized) {
  const Index n = nu + nx;
  const Index rank = std::min(nu, num_exact);
  const Index nk = nu + num_regularized;
  const Index round_up = 20;  // Once per block.
  return nu + num_exact * (num_exact + 1) + PivotWork(num_exact, n, nu) +
         (4 * n + num_regularized) * rank + n * nu +
         num_regularized * (nu + num_regularized + nx + 1) +
         nk * (nk + 5 + nx) + round_up;
}

Index Elimination::MaxVectors(Index nu, Index num_exact,
                              Index num_regularized) {
  return num_exact + 2 * nu + num_regularized + 3;
}

Index Elimination::MaxIndices(Index nu, Index num_regularized) {
  return 2 * nu + num_regularized + 2;
}

PivotStatus Elimination::Factor(Index nu, MatrixMap m, SizedRows rows,
                                double* column_size, MatrixMap c,
                                const double* d, RowTape& tape,
                                Arenas& arenas) {
  MatrixMap e = rows.value;
  const Index n = m.rows();
  nu_ = nu;
  nx_ = n - nu;
  ne_ = e.rows();
  nc_ = c.rows();
  rank_ = 0;
  nf_ = nu;

  double* size = arenas.factors.Take(nu);
  for (Index j = 0; j < nu; ++j) size[j] = std::abs(m(j, j));

  if (ne_ > 0) {
    transform_ = arenas.factors.Take(ne_ * ne_);
    MatrixMap transform = Mat(transform_, ne_, ne_);
    order_ = arenas.indices.Take(nu);
    if (tape.knows_next()) {
      rank_ = tape.Play(rows, nu, transform, order_);
    } else {
      const PivotStatus status =
          EliminateRows(rows, column_size, transform, arenas);
      if (status != PivotStatus::kOk) return status;
      tape.Record(rows, nu, rank_, transform, order_);
    }
    nf_ = nu - rank_;
    if (rank_ > 0) EliminateDetermined(m, e, c, size, arenas);
    // Turn the swaps into the order they produce.
    int* order = arenas.indices.Take(nu);
    for (Index j = 0; j < nu; ++j) order[j] = static_cast<int>(j);
    for (Index r = 0; r < rank_; ++r) std::swap(order[r], order[order_[r]]);
    order_ = order;
  }
  e_hat_ = arenas.vectors.Take(ne_);
  r_b_ = arenas.vectors.Take(rank_);
  w_ = arenas.vectors.Take(nf_ + nc_);

  const Index nz = nf_ + nx_;
  return FactorReduced(Block(m, rank_, rank_, nz, nz),
                       Block(c, 0, rank_, nc_, nz), d, size + rank_, arenas);
}

PivotStatus Elimination::EliminateRows(SizedRows rows, double* column_size,
                                       MatrixMap transform, Arenas& arenas) {
  MatrixMap e = rows.value;
  const Index n = e.cols();
  VectorMap scales(arenas.factors.Take(ne_), ne_);
  scales.setZero();
  bool finite = true;
  for (Index j = 0; j < n; ++j) {
    scales = scales.cwiseMax(rows.size.col(j));
    finite = finite && rows.size.col(j).allFinite() && e.col(j).allFinite();
  }
  if (!finite) return PivotStatus::kNotFinite;
  for (double& scale : scales) scale = scale > 0.0 ? 1.0 / scale : 1.0;
  for (Index j = 0; j < n; ++j) {
    e.col(j).array() *= scales.array();
    rows.size.col(j).array() *= scales.array();
  }
  double* work = arenas.factors.Take(PivotWork(ne_, n, nu_));
  rank_ = RankRevealingEliminate(rows, nu_, kRankTolerance, transform, order_,
                                 column_size, work);
  for (Index i = 0; i < ne_; ++i) transform.col(i) *= scales[i];
  arenas.factors.Return(scales.data());
  return PivotStatus::kOk;
}

void Elimination::EliminateDetermined(MatrixMap m, const MatrixMap& e,
                                      MatrixMap c, double* size,
                                      Arenas& arenas) {
  const Index n = m.rows();
  const Index nz = nf_ + nx_;
  Mirror(m);
  for (Index r = 0; r < rank_; ++r) {
    const Index j = order_[r];
    if (j == r) continue;
    m.row(r).swap(m.row(j));
    m.col(r).swap(m.col(j));
    if (nc_ > 0) c.col(r).swap(c.col(j));
    std::swap(size[r], size[j]);
  }
  m_b_ = arenas.factors.Take(n * rank_);
  MatrixMap m_b = Mat(m_b_, n, rank_);
  m_b = m.leftCols(rank_);
  v_ = arenas.factors.Take(rank_ * nz);
  MatrixMap v = Mat(v_, rank_, nz);
  v = Block(e, 0, rank_, rank_, nz);

  // With W = M_2b - V' M_bb / 2, the new matrix is
  //   M_22 - M_2b V - V' M_2b' + V' M_bb V = M_22 - W V - V' W'.
  q_ = arenas.factors.Take(nz * rank_);
  MatrixMap q = Mat(q_, nz, rank_);
  q = m_b.bottomRows(nz);
  const MatrixMap m_bb = Block(m_b, 0, 0, rank_, rank_);
  TransposeMultiplyAdd(-0.5, v, m_bb, q);
  MatrixMap m_22 = Block(m, rank_, rank_, nz, nz);
  MatrixMap v_transposed = Mat(arenas.factors.Take(nz * rank_), nz, rank_);
  v_transposed = v.transpose();
  // What cancels here has to count as part of the pivot's size.
  for (Index b = 0; b < rank_; ++b) {
    for (Index j = 0; j < nf_; ++j) {
      size[rank_ + j] += 2.0 * std::abs(v_transposed(j, b) * q(j, b));
    }
  }
  SubtractBothProducts(q, v_transposed, m_22);
  arenas.factors.Return(v_transposed.data());
  // From here on q is M_2b - V' M_bb, for the right-hand sides.
  TransposeMultiplyAdd(-0.5, v, m_bb, q);

  if (nc_ > 0) {
    c_b_ = arenas.factors.Take(nc_ * rank_);
    MatrixMap c_b = Mat(c_b_, nc_, rank_);
    c_b = c.leftCols(rank_);
    MultiplyAdd(-1.0, c_b, v, Block(c, 0, rank_, nc_, nz));
  }
}

PivotStatus Elimination::FactorReduced(MatrixMap m, const MatrixMap& c,
                                       const double* d, const double* size,
                                       Arenas& arenas) {
  const Index nz = nf_ + nx_;
  MatrixMap p = Block(m, nf_, nf_, nx_, nx_);
  method_ = Method::kCholesky;
  double smallest = kInfinity;
  l_ = arenas.factors.Take(nz * nf_);
  MatrixMap l = Mat(l_, nz, nf_);
  l = m.leftCols(nf_);
  PivotStatus status = PanelCholesky(l, size, kPivotTolerance, &smallest);
  const MatrixMap l_x = Block(l, nf_, 0, nx_, nf_);
  if (nc_ == 0) {
    if (status == PivotStatus::kOk) SymmetricUpdate(-1.0, l_x, p);
    return status;
  }
  if (status == PivotStatus::kNotFinite || !c.allFinite()) {
    return PivotStatus::kNotFinite;
  }

  // If R is nearly singular next to C_f, the rows have to determine controls,
  // and eliminating R first would lose accuracy.
  if (status == PivotStatus::kOk && nf_ > 0) {
    const double largest = c.leftCols(nf_).cwiseAbs().maxCoeff();
    if (smallest < 1e-6 * largest) status = PivotStatus::kNotPositive;
  }
  if (status == PivotStatus::kOk) {
    c_f_ = arenas.factors.Take(nc_ * nf_);
    l_s_ = arenas.factors.Take(nc_ * nc_);
    c_x_ = arenas.factors.Take(nc_ * nx_);
    MatrixMap c_f = Mat(c_f_, nc_, nf_);
    MatrixMap l_s = Mat(l_s_, nc_, nc_);
    MatrixMap c_x = Mat(c_x_, nc_, nx_);
    c_f = c.leftCols(nf_);
    for (Index j = 0; j < nf_; ++j) {  // C_f L^-T.
      for (Index k = 0; k < j; ++k) c_f.col(j) -= l(j, k) * c_f.col(k);
      c_f.col(j) /= l(j, j);
    }
    l_s.setZero();
    l_s.diagonal() = ConstVectorMap(d, nc_);
    SymmetricUpdate(1.0, c_f, l_s);
    double* scale = arenas.factors.Take(nc_);
    for (Index i = 0; i < nc_; ++i) scale[i] = l_s(i, i);
    double unused;
    status = PanelCholesky(l_s, scale, kPivotTolerance, &unused);
    if (status == PivotStatus::kNotFinite) return status;
    if (status == PivotStatus::kOk) {
      method_ = Method::kQuasiDefinite;
      c_x = c.rightCols(nx_);
      if (nx_ > 0 && nf_ > 0) c_x.noalias() -= c_f * l_x.transpose();
      SolveLower(l_s, c_x);
      SymmetricUpdate(-1.0, l_x, p);
      TransposeMultiplyAddLower(1.0, c_x, c_x, p);
      return PivotStatus::kOk;
    }
  }

  // [R C_f'; C_f -D] as it is. It has the right signs exactly if
  // R + C_f' D^-1 C_f is positive definite.
  method_ = Method::kIndefinite;
  const Index nk = nf_ + nc_;
  MatrixMap k = Mat(arenas.factors.Take(nk * nk), nk, nk);
  k.setZero();
  k.topLeftCorner(nf_, nf_) = m.topLeftCorner(nf_, nf_);
  k.bottomLeftCorner(nc_, nf_) = c.leftCols(nf_);
  for (Index i = 0; i < nc_; ++i) k(nf_ + i, nf_ + i) = -d[i];
  Mirror(k);
  k_x_ = arenas.factors.Take(nk * nx_);
  MatrixMap k_x = Mat(k_x_, nk, nx_);
  for (Index j = 0; j < nx_; ++j) {
    k_x.col(j).head(nf_) = m.row(nf_ + j).head(nf_).transpose();
    k_x.col(j).tail(nc_) = c.col(nf_ + j);
  }
  double* d_inverse = arenas.factors.Take(2 * nk);
  double* work = arenas.factors.Take(3 * nk);
  Index positive = 0;
  Index negative = 0;
  FactorIndefinite(k, d_inverse, arenas.indices.Take(nk), work, &k_, &positive,
                   &negative);
  if (positive != nf_ || negative != nc_) return PivotStatus::kNotPositive;
  SolveIndefinite(k_, k_x);
  for (Index j = 0; j < nx_; ++j) {
    for (Index i = j; i < nx_; ++i) {
      p(i, j) -= m.row(nf_ + i).head(nf_).dot(k_x.col(j).head(nf_)) +
                 c.col(nf_ + i).dot(k_x.col(j).tail(nc_));
    }
  }
  return PivotStatus::kOk;
}

void Elimination::Backward(const double* r_u, double* r_x, const double* e,
                           const double* c) {
  const Index nz = nf_ + nx_;
  VectorMap q_x(r_x, nx_);
  VectorMap w(w_, nf_);
  VectorMap w_c(w_ + nf_, nc_);
  if (nc_ > 0) w_c = ConstVectorMap(c, nc_);
  if (ne_ > 0) {
    VectorMap(e_hat_, ne_).setZero();
    Apply(1.0, Mat(transform_, ne_, ne_), e, e_hat_);
    for (Index i = 0; i < rank_; ++i) r_b_[i] = r_u[order_[i]];
    for (Index i = 0; i < nf_; ++i) w[i] = r_u[order_[rank_ + i]];
  } else {
    w = ConstVectorMap(r_u, nu_);
  }
  if (rank_ > 0) {
    const ConstMatrixMap q = Mat(q_, nz, rank_);
    Apply(-1.0, Block(q, 0, 0, nf_, rank_), e_hat_, w_);
    Apply(-1.0, Block(q, nf_, 0, nx_, rank_), e_hat_, r_x);
    if (nc_ > 0) Apply(-1.0, Mat(c_b_, nc_, rank_), e_hat_, w_ + nf_);
    const ConstMatrixMap v = Mat(v_, rank_, nz);
    ApplyTransposed(-1.0, Block(v, 0, 0, rank_, nf_), r_b_, w_);
    ApplyTransposed(-1.0, Block(v, 0, nf_, rank_, nx_), r_b_, r_x);
  }

  if (method_ == Method::kIndefinite) {
    const Index nk = nf_ + nc_;
    const VectorMap w_all(w_, nk);
    q_x.noalias() -= Mat(k_x_, nk, nx_).transpose() * w_all;
    // Solved in the forward pass, which has room to work in.
    return;
  }
  const ConstMatrixMap l = Mat(l_, nz, nf_);
  SolveLower(l, Mat(w_, nf_, 1));
  Apply(-1.0, Block(l, nf_, 0, nx_, nf_), w_, r_x);
  if (nc_ > 0) {
    w_c = -w_c;
    w_c.noalias() += Mat(c_f_, nc_, nf_) * w;
    SolveLower(Mat(l_s_, nc_, nc_), Mat(w_ + nf_, nc_, 1));
    q_x.noalias() -= Mat(c_x_, nc_, nx_).transpose() * w_c;
  }
}

void Elimination::Forward(const double* x_data, const double* y_leftover,
                          double* u, double* y_e, double* y_c,
                          double* work) const {
  const Index n = nu_ + nx_;
  const Index nz = nf_ + nx_;
  const ConstVectorMap x(x_data, nx_);
  VectorMap z(work, n);  // [u_b; u_f; x].
  z.tail(nx_) = x;
  VectorMap u_f(work + rank_, nf_);
  VectorMap y(y_c, nc_);
  if (method_ == Method::kIndefinite) {
    const Index nk = nf_ + nc_;
    // w_ is overwritten, which is fine: Backward() comes before every
    // Forward().
    SolveIndefinite(k_, Mat(w_, nk, 1));
    VectorMap(w_, nk).noalias() -= Mat(k_x_, nk, nx_) * x;
    u_f = ConstVectorMap(w_, nf_);
    y = ConstVectorMap(w_ + nf_, nc_);
  } else {
    const ConstMatrixMap l = Mat(l_, nz, nf_);
    u_f = ConstVectorMap(w_, nf_);
    ApplyTransposed(-1.0, Block(l, nf_, 0, nx_, nf_), x_data, u_f.data());
    if (nc_ > 0) {
      y = ConstVectorMap(w_ + nf_, nc_);
      y.noalias() += Mat(c_x_, nc_, nx_) * x;
      SolveLowerTransposed(Mat(l_s_, nc_, nc_), Mat(y_c, nc_, 1));
      u_f.noalias() -= Mat(c_f_, nc_, nf_).transpose() * y;
    }
    SolveLowerTransposed(l, Mat(work + rank_, nf_, 1));
  }
  if (ne_ == 0) {
    VectorMap(u, nu_) = z.head(nu_);
    return;
  }

  VectorMap u_b(work, rank_);
  u_b = ConstVectorMap(e_hat_, rank_);
  Apply(-1.0, Mat(v_, rank_, nz), work + rank_, work);
  // Multipliers of the transformed rows: stationarity in u_b gives those that
  // determined a control.
  VectorMap y_hat(work + n, ne_);
  auto nu = y_hat.head(rank_);
  nu = ConstVectorMap(r_b_, rank_);
  ApplyTransposed(-1.0, Mat(m_b_, n, rank_), work, y_hat.data());
  if (nc_ > 0) nu.noalias() -= Mat(c_b_, nc_, rank_).transpose() * y;
  y_hat.tail(ne_ - rank_) = ConstVectorMap(y_leftover, ne_ - rank_);
  VectorMap(y_e, ne_).setZero();
  ApplyTransposed(1.0, Mat(transform_, ne_, ne_), y_hat.data(), y_e);
  for (Index i = 0; i < nu_; ++i) u[order_[i]] = z[i];
}

void Elimination::Gain(MatrixMap gain, double* work) const {
  const Index nz = nf_ + nx_;
  MatrixMap z = Mat(work, nz, nx_);  // [u_f; x] per unit of x.
  work += nz * nx_;
  z.bottomRows(nx_).setIdentity();
  if (method_ == Method::kIndefinite) {
    z.topRows(nf_) = -Mat(k_x_, nf_ + nc_, nx_).topRows(nf_);
  } else {
    const ConstMatrixMap l = Mat(l_, nz, nf_);
    MatrixMap u_f = Mat(work, nf_, nx_);
    u_f = -l.bottomRows(nx_).transpose();
    if (nc_ > 0) {
      MatrixMap y = Mat(work + nf_ * nx_, nc_, nx_);
      y = Mat(c_x_, nc_, nx_);
      SolveLowerTransposed(Mat(l_s_, nc_, nc_), y);
      u_f.noalias() -= Mat(c_f_, nc_, nf_).transpose().lazyProduct(y);
    }
    SolveLowerTransposed(l, u_f);
    z.topRows(nf_) = u_f;
  }
  for (Index i = 0; i < nf_; ++i) {
    gain.row(ne_ > 0 ? order_[rank_ + i] : i) = z.row(i);
  }
  if (rank_ > 0) {
    MatrixMap u_b = Mat(work, rank_, nx_);
    u_b.noalias() = -Mat(v_, rank_, nz).lazyProduct(z);
    for (Index i = 0; i < rank_; ++i) gain.row(order_[i]) = u_b.row(i);
  }
}

}  // namespace talweg::riccati
