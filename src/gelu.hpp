#pragma once
#include <cmath> 
constexpr float INV_SQRT2   = 0.7071067811865475f; 
constexpr float INV_SQRT2PI = 0.3989422804014327f; 
struct GELU {
    void forward(const float* X, float* Y, int size) const{
        for (int i =0; i<size;i++){
            Y[i] = X[i] * (0.5f*(1+std::erff(X[i]*INV_SQRT2)));
        }
    }
    void backward(const float* X, const float* dY, float* dX, int size) const{
        for (int i =0; i<size;i++){
            dX[i] = dY[i] * ((0.5f*(1+std::erff(X[i]*INV_SQRT2)))+X[i]*INV_SQRT2PI*std::expf(-0.5f * X[i]*X[i]));
        }
    }
};