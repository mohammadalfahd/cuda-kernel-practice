#include <iostream>
#include <cuda_runtime.h>
#include <random>

__global__ void vecadd(float *a,float* b,float *c,int N){
  int i = threadIdx.x+blockDim.x*blockIdx.x;

  if(i<N){
    c[i]=a[i]+b[i];
  }
}

void initvec(float *vec,int N){

  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_int_distribution<int> dist(0,99);

  for(int i=0;i<N;i++){
      vec[i]=dist(gen);
  }
}

int main(){

  const int N=8;
  const int size=N*sizeof(float);

  float *vec1,*vec2,*vec3;

  cudaMallocManaged(&vec1,size);
  cudaMallocManaged(&vec2,size);
  cudaMallocManaged(&vec3,size);

  initvec(vec1,N);
  initvec(vec2,N);

  int threadsPerBlock = 256;
  int blocksPerGrid = (N + threadsPerBlock - 1) / threadsPerBlock;

  vecadd<<<blocksPerGrid,threadsPerBlock>>>(vec1,vec2,vec3,N);
  cudaDeviceSynchronize();

  for(int i=0;i<N;i++){
      std::cout<<"element : "<<" = "<<vec3[i]<<"\n";
  }

  cudaFree(vec1);
  cudaFree(vec2);
  cudaFree(vec3);

  return 0;
}
