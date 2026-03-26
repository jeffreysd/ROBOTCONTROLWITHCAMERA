
#pragma once
#include <vector>
#include <stdexcept>
#include <cmath>
#include <algorithm>

namespace curvesmooth {

struct Matrix {
  int r{0}, c{0};
  std::vector<double> data;

  Matrix() = default;
  Matrix(int rows, int cols, double val=0.0) : r(rows), c(cols), data((size_t)rows*cols, val) {}
  int rows() const { return r; }
  int cols() const { return c; }
  double& operator()(int i, int j){ return data[(size_t)i*c + j]; }
  double operator()(int i, int j) const { return data[(size_t)i*c + j]; }

  Matrix block(int i0, int j0, int rows, int cols) const {
    Matrix out(rows, cols);
    for(int i=0;i<rows;i++) for(int j=0;j<cols;j++) out(i,j) = (*this)(i0+i, j0+j);
    return out;
  }
};

inline Matrix matmul(const Matrix& A, const Matrix& B){
  if (A.c != B.r) throw std::runtime_error("matmul dim mismatch");
  Matrix C(A.r, B.c, 0.0);
  for(int i=0;i<A.r;i++){
    for(int k=0;k<A.c;k++){
      double aik = A(i,k);
      for(int j=0;j<B.c;j++) C(i,j) += aik * B(k,j);
    }
  }
  return C;
}

// Solve A X = B (A is n x n, B is n x m) via Gaussian elimination with partial pivoting.
inline Matrix solveLinearSystem(Matrix A, Matrix B){
  if (A.r != A.c) throw std::runtime_error("A must be square");
  int n = A.r;
  if (B.r != n) throw std::runtime_error("B row mismatch");
  int m = B.c;

  // Augment [A | B]
  Matrix M(n, n+m, 0.0);
  for(int i=0;i<n;i++){
    for(int j=0;j<n;j++) M(i,j)=A(i,j);
    for(int j=0;j<m;j++) M(i,n+j)=B(i,j);
  }

  for(int col=0; col<n; col++){
    // pivot
    int piv = col;
    double best = std::abs(M(col,col));
    for(int i=col+1;i<n;i++){
      double v = std::abs(M(i,col));
      if (v > best){ best=v; piv=i; }
    }
    if (best < 1e-12) throw std::runtime_error("Singular matrix in solveLinearSystem");
    if (piv != col){
      for(int j=col;j<n+m;j++) std::swap(M(col,j), M(piv,j));
    }
    double diag = M(col,col);
    // normalize row
    for(int j=col;j<n+m;j++) M(col,j) /= diag;
    // eliminate
    for(int i=0;i<n;i++){
      if (i==col) continue;
      double f = M(i,col);
      if (std::abs(f) < 1e-15) continue;
      for(int j=col;j<n+m;j++) M(i,j) -= f * M(col,j);
    }
  }

  Matrix X(n,m);
  for(int i=0;i<n;i++) for(int j=0;j<m;j++) X(i,j)=M(i,n+j);
  return X;
}

} // namespace curvesmooth
