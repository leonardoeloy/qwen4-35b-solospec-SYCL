        auto pack=[&](bool down){
            const int kdim=down?H:D;
            // Each 16x16 tile holds 16 routes and 32 adjacent feature values.
            // Read a contiguous row, then write contiguous pairs across routes.
            q->submit([&](sycl::handler &h){
                sycl::local_accessor<sycl::half,1> tile(16*17*2,h);
                h.parallel_for(sycl::nd_range<2>({size_t(pitch),size_t(kdim/2)},{16,16}),
                        [=](sycl::nd_item<2> it){
                    const int i=it.get_local_id(0), j=it.get_local_id(1);
                    const int first=it.get_group(0)*16, base=it.get_group(1)*32;
                    const int row=first+i;
                    if(row<int(active[256])){
                        auto m=map[row];
                        int src=(down?8*m.i2+m.i1:m.i2)*kdim+base+2*j;
#pragma unroll
                        for(int u=0;u<2;u++){
                            if(down){
                                float z=gate[src+u];
                                tile[2*(17*i+j)+u]=sycl::half((z/(1.f+sycl::exp(-z)))*up[src+u]);
                            }else tile[2*(17*i+j)+u]=sycl::half(input[src+u]);
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                    if(first+j<int(active[256])){
                        int target=(base+2*i)*pitch+2*(first+j);
#pragma unroll
                        for(int u=0;u<2;u++)packed[target+u]=tile[2*(17*j+i)+u];
                    }
                });
            });
        };
