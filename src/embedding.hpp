#pragma once
#include <vector>
#include <random>
#include <algorithm>
#include <cassert>
struct Embedding{
    std::vector <float> E, dE; int C,V;
    Embedding(int v, int c,unsigned int seed = 42): V(v),C(c), dE(v*c,0.00f),E(v*c){
        std::normal_distribution<float> fill(0.0f, 0.02f);
        std::mt19937 rng(seed);
        for(float& f : E){
            f = fill(rng);
        }
    }
    void zero_grad(){
        for(float &f : dE){
            f=0.00f;
        }
    }
    void forward(const int * tokens, float* Y, int N){
        for (int i =0;i<N;i++){
            assert(0 <= tokens[i] && tokens[i] < V);
            std::copy_n(E.data() + tokens[i] * C, C, Y + i * C);
        }
    }
    void backward(const int* tokens, const float *dY, int N){
        for(int i=0;i<N;i++){
            assert(0 <= tokens[i] && tokens[i] < V);
            for(int j=0;j<C;j++){
                dE[tokens[i]*C+j]+=dY[i*C+j];
            }
        }
    }
};