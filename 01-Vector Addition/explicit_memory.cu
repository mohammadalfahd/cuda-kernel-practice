#include <iostream>
#include <cuda_runtime.h>
#include <random>

__global__ void vecadd(float *a,float* b,float *c,int N){
  int rows = threadIdx.x+blockDim.x*blockIdx.x;
  int cols = threadIdx.y+blockDim.y*blockIdx.y;


  if(rows<N && cols<N){
    c[rows*N+cols]=a[rows*N+cols]+b[rows*N+cols];
  }
}

void initvec(float *vec,int N){

  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_int_distribution<int> dist(0,99);

  for(int i=0;i<N;i++){
    for(int j=0;j<N;j++){
      vec[i+N*j]=dist(gen);
    }
  }
}

int main(){

  const int N=8;
  const int size=N*N*sizeof(float);

  float *vec1,*vec2,*vec3;

  float *dev_vec1,*dev_vec2,*dev_vec3;

  cudaMallocHost(&vec1,size);
  cudaMallocHost(&vec2,size);
  cudaMallocHost(&vec3,size);

  initvec(vec1,N);
  initvec(vec2,N);

  cudaMalloc(&dev_vec1,size);
  cudaMalloc(&dev_vec2,size);
  cudaMalloc(&dev_vec3,size);

  cudaMemset(dev_vec3,0,size);

  cudaMemcpy(dev_vec1,vec1,size,cudaMemcpyDefault);
  cudaMemcpy(dev_vec2,vec2,size,cudaMemcpyDefault);

  dim3 threads(4,4);
  dim3 blocks(2,2);

  vecadd<<<blocks,threads>>>(dev_vec1,dev_vec2,dev_vec3,N);
  cudaDeviceSynchronize();

  cudaMemcpy(vec3,dev_vec3,size,cudaMemcpyDefault);

  for(int i=0;i<N;i++){
    for(int j=0;j<N;j++){
      std::cout<<"element : "<<" = "<<vec3[j*N+i]<<"\n";
    }
  }

  cudaFree(dev_vec1);
  cudaFree(dev_vec2);
  cudaFree(dev_vec3);
  cudaFreeHost(vec1);
  cudaFreeHost(vec2);
  cudaFreeHost(vec3);

  return 0;
}


}
