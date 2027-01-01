#pragma once
#include <algorithm>
#include <cmath>

struct softmaxCE{
    int V;
    softmaxCE(int vocab): V(vocab){};
    float forward_backward(float* logitsbuffer, const int* targets, int N, bool compute_grad){
        float loss = 0.0f;
        for(int i=0;i<N;i++){
            assert(0 <= targets[i] && targets[i] < V);
            float* row = i*V + logitsbuffer;
            float zy = row[targets[i]];
            float max_val = *std::max_element(row, row + V);
            float sum =0.0f;
            if (compute_grad){
                for(int j=0;j<V;j++){
                    row[j] = std::expf(row[j]-max_val);
                    sum+=row[j];
                }
                float scale = 1 / (sum*N);
                for(int j=0;j<V;j++){
                    row[j] *= scale;
                }
                row[targets[i]] -=1.0f / N;
            }
            else { 
                for (int j=0;j<V;j++){
                    sum+=std::expf(row[j]-max_val);
                }
            }

            loss += (max_val - zy) + std::log(sum);
        }
        return loss/N;
    }
};