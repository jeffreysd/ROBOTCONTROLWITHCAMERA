
#include "global_interpolation_fitting.hpp"
#include <cmath>
#include <numeric>
#include <algorithm>

namespace curvesmooth {

void GlobalInterpolationFitting::CalculateKnotVector(const Matrix& points,
                                                     std::vector<double>& U,
                                                     std::vector<double>& u,
                                                     std::vector<double>& Knots,
                                                     int degree)
{
  const int n = points.rows();
  std::vector<double> temp(std::max(0, n-1), 0.0);
  for (int i=0;i<n-1;i++){
    double dx = points(i+1,0) - points(i,0);
    double dy = points(i+1,1) - points(i,1);
    double dz = (points.cols()>=3)? (points(i+1,2)-points(i,2)) : 0.0;
    temp[i] = std::sqrt(dx*dx + dy*dy + dz*dz);
  }
  double sumTemp = std::accumulate(temp.begin(), temp.end(), 0.0);
  if (sumTemp <= 0) sumTemp = 1.0;

  u.assign(n+2, 0.0);
  U.assign(n + degree + 5, 0.0);
  Knots.assign(n + degree + 5, 0.0);

  u[0]=0; u[1]=0; u[n+1]=sumTemp;
  for (int i=2;i<n+1;i++){
    u[i] = u[i-1] + temp[i-2];
  }

  for (int i=0;i<degree+1;i++){ U[i]=0; Knots[i]=0; }
  for (int i=n+4;i<n+degree+5;i++){ U[i]=sumTemp; Knots[i]=1; }

  for (int j=0;j<n-degree+3;j++){
    double tempu=0;
    for (int i=j;i<=j+degree-1;i++) tempu += u[i];
    U[j+degree+1] = tempu/degree;
    Knots[j+degree+1] = U[j+degree+1] / sumTemp;
  }
}

static double N_basis(const std::vector<double>& Knots, int i, int k, double u){
  if (k==0){
    if (u >= Knots[i] && u <= Knots[i+1]) return 1.0;
    return 0.0;
  }
  double a=0,b=0;
  if (Knots[i+k]-Knots[i] != 0.0) a = (u - Knots[i])/(Knots[i+k]-Knots[i]);
  if (Knots[i+k+1]-Knots[i+1] != 0.0) b = (Knots[i+k+1]-u)/(Knots[i+k+1]-Knots[i+1]);
  return a*N_basis(Knots,i,k-1,u) + b*N_basis(Knots,i+1,k-1,u);
}

Matrix GlobalInterpolationFitting::SolveControlPoints(const Matrix& points,
                                                      const std::vector<double>& Knots,
                                                      int p)
{
  const int n = points.rows();
  const int d = points.cols();
  Matrix Q(n+4, d, 0.0);

  for (int j=0;j<d;j++){
    Q(0,j)=points(0,j);
    Q(1,j)=points(0,j);
    Q(n+2,j)=points(n-1,j);
    Q(n+3,j)=points(n-1,j);
    for (int i=2;i<n+2;i++){
      Q(i,j)=points(i-2,j);
    }
  }

  std::vector<double> uvals(n+4, 0.0);
  for(int i=0;i<n+4;i++){
    double t = double(i)/(n+3);
    uvals[i]=t;
  }

  const int m = n+4;
  Matrix Nmat(m,m,0.0);
  for(int r=0;r<m;r++){
    double uu = uvals[r];
    for(int c=0;c<m;c++){
      Nmat(r,c) = N_basis(Knots, c, p, uu);
    }
  }

  return SolveLinearSystem(Nmat, Q);
}

Matrix GlobalInterpolationFitting::MultiplyAndSlice(const Matrix& A, const Matrix& B, int startRow, int endRow){
  Matrix C = matmul(A,B);
  int rows = endRow - startRow + 1;
  return C.block(startRow, 0, rows, C.cols());
}

Matrix GlobalInterpolationFitting::SolveLinearSystem(const Matrix& A, const Matrix& B){
  return solveLinearSystem(A,B);
}

Matrix GlobalInterpolationFitting::SolveFitFiveAxisControlPoints(const Matrix& points,
                                                                 const std::vector<double>& Knots,
                                                                 int p)
{
  Matrix xyz(points.rows(), 3);
  for(int i=0;i<points.rows();++i) for(int j=0;j<3;++j) xyz(i,j)=points(i,j);
  Matrix Pxyz = SolveControlPoints(xyz, Knots, p);
  if (points.cols() < 5) return Pxyz;

  Matrix Pac(Pxyz.rows(), 5, 0.0);
  for(int i=0;i<Pxyz.rows();++i) for(int j=0;j<3;++j) Pac(i,j)=Pxyz(i,j);

  for(int i=0;i<Pac.rows();++i){
    double t = double(i)/(Pac.rows()-1);
    int idx = std::min(points.rows()-1, std::max(0, int(std::round(t*(points.rows()-1)))));
    Pac(i,3)=points(idx,3);
    Pac(i,4)=points(idx,4);
  }
  return Pac;
}

} // namespace curvesmooth
