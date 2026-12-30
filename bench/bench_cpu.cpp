#include <Accelerate/Accelerate.h>
#include <chrono>
#include <iostream>
#include <vector>


int main(){
    const int num_tokens = 16384, in_width = 384, out_width = 1536;
    std::vector<float> A(num_tokens*in_width,0.01f),B(in_width*out_width,0.01f),C(num_tokens*out_width,0.01f);
    for (int i = 0; i < 5; i++) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
            num_tokens, out_width, in_width,
            1.0f, A.data(), in_width,
            B.data(), out_width,
            0.0f, C.data(), out_width);
    }
    auto start = std::chrono::steady_clock::now();
    for (int i=0; i<10000;i++){
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
            num_tokens, out_width, in_width,
            1.0f, A.data(), in_width,
            B.data(), out_width,
            0.0f, C.data(), out_width);
    }
    auto end = std::chrono::steady_clock::now();
    double seconds = std::chrono::duration<double>(end - start).count(); 
    std::cout << 20000.0*num_tokens*in_width*out_width / (seconds * 1e9) << "GFLOPS \n";
    
    
    start = std::chrono::steady_clock::now();
    for (int i=0; i<10000;i++){
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
            num_tokens, in_width, out_width,
            1.0f, C.data(), out_width,
            B.data(), out_width,
            0.0f, A.data(), in_width);
    }
    end = std::chrono::steady_clock::now();
    seconds = std::chrono::duration<double>(end - start).count(); 
    std::cout << 20000.0*num_tokens*in_width*out_width / (seconds * 1e9) << "GFLOPS \n";
    
    
    start = std::chrono::steady_clock::now();
    for (int i=0; i<10000;i++){
        cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
            in_width, out_width, num_tokens,
            1.0f, A.data(), in_width,
            C.data(), out_width,
            0.0f, B.data(), out_width);
    }
    end = std::chrono::steady_clock::now();
    seconds = std::chrono::duration<double>(end - start).count(); 
    std::cout << 20000.0*num_tokens*in_width*out_width / (seconds * 1e9) << "GFLOPS \n";

}

