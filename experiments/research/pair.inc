void q4_pair(const char *gate,const char *up,size_t stride,const ggml_sycl_grouped_gemm_tile *tiles,
             const sycl::half *packed,float *g,float *u,const mmid_row_mapping *map,int nt,sycl::queue *q){
    using arch=grouped_gemm_arch<16,16,true>;
    using kernel=q4_pair_kernel<block_q6_K,1,sycl::half,false,arch>;
    ggml_sycl_grouped_gemm_rows layout{(char*)g,const_cast<mmid_row_mapping*>(map),8,512*4,8*512*4};
    q->parallel_for(sycl::nd_range<1>(size_t(nt)*32*2,1),
        kernel{gate,stride,tiles,packed,g,512,nt*32,2048,layout,up,(char*)u});
}
