#include <vector>
#include <random>
#include <cassert>
#include <iostream>
#include "layernorm.hpp"
#include "gelu.hpp"
#include "linear.hpp"
#include <cmath>
#include <algorithm> 
#include "embedding.hpp"
#include "softmaxCE.hpp"
void fill_random(std::vector<float>& v, std::mt19937& rng,float low = -1.0f, float high = 1.0f){
    std::uniform_real_distribution<float> fill(low, high);
    for (float& f:v){
        f=fill(rng);
    }
}
void fill_random(std::vector<int>& v, std::mt19937& rng,int low = -1.0, int high = 1.0){
   std::uniform_int_distribution<int> fill(low, high);
    for (int& x : v) x = fill(rng);
} 
float dot(const std::vector<float>& a, const std::vector<float>& b){
    assert (a.size() == b.size());
    float loss = 0;
    for(int i=0;i<b.size();i++){
        loss+= a[i]*b[i];
    }
    return loss;
}
template <typename LossFn>
void check_grad(const char* name, std::vector<float>& param, const std::vector<float>& analytical, LossFn loss_fn, float floor = 1e-1f,float h = 1e-2f,float tol = 1e-2f){
    assert(param.size() == analytical.size()); float max_error = 0.0f;
    for(int i =0;i<param.size();i++){
        float orig = param[i];
        param[i]+=h;
        float up = loss_fn();
        param[i]-=2*h;
        float down= loss_fn();
        param[i]=orig;
        float numerical = (up-down)/(2*h);
        float denom = std::max({floor, std::abs(analytical[i]), std::abs(numerical)});
        float err = std::abs(analytical[i] - numerical) / denom;
        max_error = std::max(max_error, err);
    }
    bool ok = max_error < tol;
    std::cout << (ok ? "PASS " : "FAIL ") << name << "max error = " << max_error << "\n";
    assert(ok);
}
void test_gelu(std::mt19937& rng){
    GELU gelu; int N = 256;
    std::vector <float> X(N), Y(N), dY(N), dX(N);
    fill_random(dY,rng,-4.0,4.0);fill_random(X,rng,-4.0,4.0);
    gelu.forward(X.data(),Y.data(),N);
    gelu.backward(X.data(),dY.data(),dX.data(),N);
    auto loss_fn = [&]() {
        gelu.forward(X.data(), Y.data(), N);
        return dot(Y, dY);
    };

    check_grad("GELU::dX", X, dX, loss_fn);
}
void test_linear(std::mt19937& rng,int N=4, int in_features = 5 , int out_features=6){
    std::vector < float> X(N*in_features),dX(N*in_features), Y(N*out_features), dY(N*out_features);
    fill_random(X,rng);fill_random(dY,rng);
    Linear lin(in_features,out_features);
    fill_random(lin.B,rng);
    fill_random(lin.W,rng);
    lin.zero_grad();
    lin.forward(X.data(),Y.data(),N);
    lin.backward(X.data(),dY.data(),dX.data(),N);
    auto loss_fn =[&X,&dY,&Y,&N,&lin](){ lin.forward(X.data(), Y.data(), N);return dot(dY,Y);};
    check_grad("Linear::dX", X, dX, loss_fn);
    check_grad("Linear::dW", lin.W, lin.dW, loss_fn);
    check_grad("Linear::db", lin.B, lin.dB, loss_fn);

}
void test_layer_norm(std::mt19937& rng,int N=4, int D =10){
    std::vector <float> X(N*D),dX(N*D), Y(N*D), dY(N*D);
    fill_random(X,rng);fill_random(dY,rng);
    LayerNorm LN(D);
    fill_random(LN.beta,rng);
    fill_random(LN.gamma,rng);
    LN.zero_grad();
    LN.forward(X.data(),Y.data(),N);
    LN.backward(dY.data(),dX.data(),N);
    auto loss_fn =[&X,&dY,&Y,&N,&LN](){ LN.forward(X.data(), Y.data(), N);return dot(dY,Y);};
    check_grad("LayerNorm::dX", X, dX, loss_fn);
    check_grad("LayerNorm::dgamma", LN.gamma, LN.dgamma, loss_fn);
    check_grad("LayerNorm::dbeta", LN.beta, LN.dbeta, loss_fn);
}
void test_embedding(std::mt19937& rng,int V = 4, int C = 6,int  N = 5){
    std::vector <float> Y(N*C), dY(N*C);
    fill_random(dY,rng);
    std::uniform_int_distribution<int> tok_dist(0, V - 1);
    std::vector<int> tokens(N);
    for (int& t : tokens) {
        t = tok_dist(rng);
    }
    Embedding emb(V, C);
    emb.zero_grad();
    emb.forward(tokens.data(), Y.data(), N);
    emb.backward(tokens.data(), dY.data(), N);
    auto loss_fn =[&tokens,&emb,&Y,&N,&dY](){ emb.forward(tokens.data(), Y.data(), N);return dot(dY,Y);};
    check_grad("Embedding::dE", emb.E, emb.dE, loss_fn);

}
void test_softmaxCE(std::mt19937& rng, int V = 7, int N = 4){
    softmaxCE SMCE(V);
    std::vector <float> logits(N*V); std::vector <int> targets(N);
    fill_random(logits,rng,-3.0f,3.0f);fill_random(targets,rng,0,V-1);
    std::vector <float> copy  = logits;
    SMCE.forward_backward(copy.data(),targets.data(),N,true);
    auto loss_fn =[&](){return SMCE.forward_backward(logits.data(),targets.data(),N,false);};
    check_grad("SoftmaxCE:dz", logits,copy,loss_fn,1e-2f);

}
int main() {
    std::mt19937 rng(42);
    test_gelu(rng);
    test_linear(rng);
    test_layer_norm(rng);
    test_embedding(rng);
    test_softmaxCE(rng);
}
    