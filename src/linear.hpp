#pragma once
#include <vector>
#include <random>
#include <Accelerate/Accelerate.h>

struct Linear{
    int in_dim, out_dim;
    std::vector<float> W,B,dW,dB; 
    Linear(int in,int out,unsigned int seed= 42):in_dim(in),out_dim(out),W(in*out),B(out,0.00f),dW(in*out,0.00f),dB(out,0.00f){
        std::mt19937 rng(seed);
        std::normal_distribution<float> dist(0.0f, 0.02f);
        for(float& w:W){
            w = dist(rng);
        }
    }
    void zero_grad(){
        dW.assign(in_dim*out_dim,0.00f);
        dB.assign(out_dim,0.00f);
    }
    void forward(const float* X, float* Y, int N) const{
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
            N, out_dim, in_dim,
            1.0f, X, in_dim,
            W.data(), out_dim,
            0.0f, Y, out_dim);
        for (int i=0;i<N;i++){
            for(int j =0;j<out_dim;j++){
                Y[i*out_dim+j]+=B[j];
            }
        }
    }
    void backward(const float* X, const float* dY, float* dX, int N){
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
            N, in_dim, out_dim,
            1.0f, dY, out_dim,
            W.data(), out_dim,
            0.0f, dX, in_dim);
        cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
            in_dim, out_dim, N,
            1.0f, X, in_dim,
            dY, out_dim,
            1.0f, dW.data(), out_dim);
        for(int k =0;k<N;k++){
            for(int j=0;j<out_dim;j++){
                dB[j]+=dY[k*out_dim+j];
            }
        }
        
    }
};