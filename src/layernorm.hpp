#pragma once
#include <vector>
#include <cmath>
#include <algorithm>

struct LayerNorm {
    int D;
    float eps;
    std::vector<float> gamma,beta,dgamma,dbeta;
    std::vector<float> rstd, xhat;  
    LayerNorm(int dim, float epsilon = 1e-5f):D(dim), eps(epsilon),gamma(dim, 1.0f), beta(dim, 0.0f),dgamma(dim, 0.0f), dbeta(dim, 0.0f) {}

    // X: (N, D) -> Y: (N, D)
    void forward(const float* X, float* Y, int N){
        rstd.resize(N);xhat.resize(N*D);
        for(int i=0;i<N;i++){
            float sum=0;
            for(int j=0;j<D;j++){
                sum+=X[i*D+j];
            }
            float mean= sum / D;
            float var=0;
            for(int j=0;j<D;j++){
                var+=(X[i*D+j]-mean) *(X[i*D+j]-mean);
            }
            rstd[i] = 1.0f / std::sqrt(var / D + eps);
            for(int j=0;j<D;j++){
                xhat[i*D+j]=(X[i*D+j]-mean)*rstd[i];
                Y[i*D+j]= xhat[i*D+j] * gamma[j]+ beta[j];
            }
        }
    }
    void backward(const float* dY, float* dX, int N){
        for(int i=0;i<N;i++){
            float m1=0;float m2=0;
            for(int j=0;j<D;j++){
                dgamma[j]+=dY[i*D+j]* xhat[i*D+j];dbeta[j]+=dY[i*D+j];
                m1+= dY[i*D+j] * gamma[j];
                m2+= dY[i*D+j] * gamma[j] * xhat[i*D+j];
            }
            m1/=D; m2/=D;
            for(int j=0;j<D;j++){
                 dX[i*D+j]= rstd[i] * (dY[i*D+j]*gamma[j] -m1 - xhat[i*D+j]*m2);
            }
        }
    }
    void zero_grad() {
    std::fill(dbeta.begin(), dbeta.end(), 0.0f); std::fill(dgamma.begin(), dgamma.end(), 0.0f);
}
};