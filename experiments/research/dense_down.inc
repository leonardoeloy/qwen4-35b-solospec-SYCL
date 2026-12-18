// nt is the upper bound on active routes. Consecutive experts can share
// the same input cache line. Extra columns in a DPAS load are discarded.
void q4_dense_down(const char *w,size_t stride,const ggml_sycl_grouped_gemm_tile *tiles,
                   const sycl::half *packed,float *dst,mmid_row_mapping *map,int nt,sycl::queue *q){
    using arch=grouped_gemm_arch<16,16,true>;
    using kernel=q4_dense_kernel<block_q6_K,1,sycl::half,false,arch>;
    ggml_sycl_grouped_gemm_rows layout{(char*)dst,map,8,2048*4,8*2048*4};
    q->parallel_for(sycl::nd_range<1>(size_t(nt)*128,1),
        kernel{w,stride,tiles,packed,dst,2048,nt+16,512,layout});
}
